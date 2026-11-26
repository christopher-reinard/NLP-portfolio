import re
from functools import lru_cache

from transformers import pipeline

from src.safety_guardrails.labels import KEPT_AS_ATTRIBUTES
from src.safety_guardrails.masking import Mapping, mask
from src.safety_guardrails.r_bilstm_detector import RBiLSTMDetector
from src.safety_guardrails.regex_detector import RegexDetector
from src.safety_guardrails.schemas import EntityOut, FilterResponse, ModelEnum
from src.safety_guardrails.spans import Detector, merge
from src.safety_guardrails.transformer_detector import TransformerDetector

TOXICITY_THRESHOLD = 0.5
TOXICITY_MODELS = {
    "textdetox/xlmr-large-toxicity-classifier-v2": "toxic",
    "gravitee-io/distilbert-multilingual-toxicity-classifier": "toxic",
}


@lru_cache(maxsize=2)
def get_detector(model: ModelEnum) -> Detector:
    if model == ModelEnum.BILSTM:
        return RBiLSTMDetector()
    if model == ModelEnum.XLM_R_V2:
        return TransformerDetector("models/xlmr-pii-v2")
    return TransformerDetector()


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
    spans = merge(RegexDetector().detect(text), get_detector(model).detect(text))
    masked_text, masked = mask(text, spans, mapping)
    score = toxicity(text)
    response = FilterResponse(
        masked_text=masked_text,
        entities=[EntityOut(start=m.start, end=m.end, label=m.label, placeholder=m.placeholder) for m in masked],
        attributes=[EntityOut(start=s.start, end=s.end, label=s.label) for s in spans if s.label in KEPT_AS_ATTRIBUTES],
        toxicity=score,
        flags={"pii": bool(masked), "toxic": score >= TOXICITY_THRESHOLD},
    )
    return response, mapping
