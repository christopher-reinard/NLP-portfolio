from functools import lru_cache

from detoxify import Detoxify

from src.safety_guardrails.labels import KEPT_AS_ATTRIBUTES
from src.safety_guardrails.masking import Mapping, mask
from src.safety_guardrails.r_bilstm_detector import RBiLSTMDetector
from src.safety_guardrails.regex_detector import RegexDetector
from src.safety_guardrails.schemas import EntityOut, FilterResponse, ModelEnum
from src.safety_guardrails.spans import Detector, merge
from src.safety_guardrails.transformer_detector import TransformerDetector

TOXICITY_THRESHOLD = 0.5


@lru_cache(maxsize=2)
def get_detector(model: ModelEnum) -> Detector:
    if model == ModelEnum.BILSTM:
        return RBiLSTMDetector()
    return TransformerDetector()


@lru_cache(maxsize=1)
def get_toxicity_model() -> Detoxify:
    return Detoxify("multilingual")


def toxicity(text: str) -> float:
    return float(get_toxicity_model().predict(text)["toxicity"])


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
