import logging
import os
import re
from functools import lru_cache

from transformers import pipeline

from src.safety_guardrails.api.schemas import EntityOut, FilterResponse, ModelEnum
from src.safety_guardrails.core.labels import KEPT_AS_ATTRIBUTES, MASKED_BY_DEFAULT
from src.safety_guardrails.core.masking import Mapping, mask
from src.safety_guardrails.core.spans import Detector, Span, merge, overlaps
from src.safety_guardrails.detectors.bilstm.detector import (
    DEFAULT_MODEL_DIR as BILSTM_MODEL_DIR,
)
from src.safety_guardrails.detectors.bilstm.detector import RBiLSTMDetector
from src.safety_guardrails.detectors.regex import RegexDetector
from src.safety_guardrails.detectors.transformer import (
    DEFAULT_MODEL_DIR as TRANSFORMER_MODEL_DIR,
)
from src.safety_guardrails.detectors.transformer import TransformerDetector

MODEL_DIRS = {
    ModelEnum.XLM_R: TRANSFORMER_MODEL_DIR,
    ModelEnum.XLM_R_V1: "models/xlmr-pii",
    ModelEnum.BILSTM: BILSTM_MODEL_DIR,
}
OVERRIDE_PATTERN = re.compile(r"!!\{([^{}]*)\}")
TOXICITY_THRESHOLD = 0.5
TOXICITY_MODELS = {
    "textdetox/xlmr-large-toxicity-classifier-v2": "toxic",
    "gravitee-io/distilbert-multilingual-toxicity-classifier": "toxic",
}


logger = logging.getLogger("uvicorn.error")


def strip_overrides(marked: str) -> tuple[str, list[Span]]:
    text, kept, last = "", [], 0
    for match in OVERRIDE_PATTERN.finditer(marked):
        text += marked[last : match.start()]
        kept.append(Span(len(text), len(text) + len(match.group(1)), "OVERRIDE"))
        text += match.group(1)
        last = match.end()
    return text + marked[last:], kept


class ModelNotInstalled(Exception):
    pass


@lru_cache(maxsize=2)
def get_detector(model: ModelEnum) -> Detector:
    model_dir = MODEL_DIRS[model]
    if not os.path.isdir(model_dir):
        raise ModelNotInstalled(f"model {model.value} is not installed, {model_dir} is missing")
    if model == ModelEnum.BILSTM:
        return RBiLSTMDetector(model_dir)
    return TransformerDetector(model_dir)


@lru_cache(maxsize=1)
def get_toxicity_models() -> list:
    return [(pipeline("text-classification", model=name, top_k=None), label) for name, label in TOXICITY_MODELS.items()]


def toxicity(text: str) -> float:
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()] or [text]
    scores = [
        next(x["score"] for x in result if x["label"] == label)
        for classifier, label in get_toxicity_models()
        for result in classifier(sentences, truncation=True)
    ]
    return float(max(scores))


def filter_text(text: str, model: ModelEnum, mapping: Mapping | None = None) -> tuple[FilterResponse, Mapping]:
    mapping = mapping or Mapping()
    text, overrides = strip_overrides(text)
    if os.environ.get("ALLOW_USER_OVERRIDE", "1") != "1":
        overrides = []
    # Regex first: merge keeps the earlier span on overlap, and checksummed IBANs beat the model.
    detected = merge(RegexDetector().detect(text), get_detector(model).detect(text))
    kept = [s for s in detected if s.label in MASKED_BY_DEFAULT and any(overlaps(s, o) for o in overrides)]
    spans = [s for s in detected if s not in kept]
    for span in kept:
        logger.info("override kept %s", span.label)
    masked_text, masked = mask(text, spans, mapping)
    score = toxicity(text)
    response = FilterResponse(
        masked_text=masked_text,
        entities=[EntityOut(start=m.start, end=m.end, label=m.label, placeholder=m.placeholder) for m in masked],
        attributes=[EntityOut(start=s.start, end=s.end, label=s.label) for s in spans if s.label in KEPT_AS_ATTRIBUTES],
        kept=[EntityOut(start=s.start, end=s.end, label=s.label) for s in kept],
        toxicity=score,
        flags={"pii": bool(masked), "toxic": score >= TOXICITY_THRESHOLD, "override": bool(kept)},
    )
    return response, mapping
