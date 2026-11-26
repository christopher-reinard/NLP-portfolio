import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.safety_guardrails.labels import LABELS
from src.safety_guardrails.spans import Span

TRAINED_LABELS = [label for label in LABELS if label not in {"IBAN", "COMPANY_TERM"}]
BIO_TAGS = ["O"] + [f"{prefix}-{label}" for label in TRAINED_LABELS for prefix in ("B", "I")]
MAX_LENGTH = 512
STRIDE = 128
DEFAULT_MODEL_DIR = "models/xlmr-pii"
EDGE_CHARS = " \t\n\r.,;:!?()[]\"'"


def tags_for_offsets(offsets: list[tuple[int, int]], spans: list[Span]) -> list[int]:
    tag_ids = []
    started: set[Span] = set()
    for start, end in offsets:
        if start == end:
            tag_ids.append(-100)
            continue
        span = next((s for s in spans if start < s.end and s.start < end), None)
        if span is None:
            tag_ids.append(BIO_TAGS.index("O"))
        elif span in started:
            tag_ids.append(BIO_TAGS.index(f"I-{span.label}"))
        else:
            started.add(span)
            tag_ids.append(BIO_TAGS.index(f"B-{span.label}"))
    return tag_ids


def spans_from_tags(text: str, tokens: list[tuple[int, int, str]]) -> list[Span]:
    spans: list[Span] = []
    current: Span | None = None
    for start, end, tag in tokens:
        prefix, _, label = tag.partition("-")
        if current and prefix == "I" and label == current.label:
            current = Span(current.start, end, label)
            continue
        if current:
            spans.append(current)
            current = None
        if prefix in ("B", "I"):
            current = Span(start, end, label)
    if current:
        spans.append(current)
    return [cleaned for span in spans if (cleaned := strip_edges(text, span)).start < cleaned.end]


def strip_edges(text: str, span: Span) -> Span:
    value = text[span.start : span.end]
    start = span.start + len(value) - len(value.lstrip(EDGE_CHARS))
    return Span(start, start + len(value.strip(EDGE_CHARS)), span.label)


class TransformerDetector:
    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR):
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir).to(self.device).eval()

    @torch.no_grad()
    def detect(self, text: str) -> list[Span]:
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            stride=STRIDE,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").tolist()
        encoded.pop("overflow_to_sample_mapping", None)
        logits = self.model(**{k: v.to(self.device) for k, v in encoded.items()}).logits
        predictions = logits.argmax(-1).tolist()

        tags_by_offset: dict[tuple[int, int], str] = {}
        for window_offsets, window_predictions in zip(offsets, predictions):
            for (start, end), tag_id in zip(window_offsets, window_predictions):
                if start != end:
                    tags_by_offset.setdefault((start, end), BIO_TAGS[tag_id])
        tokens = [(start, end, tag) for (start, end), tag in sorted(tags_by_offset.items())]
        return spans_from_tags(text, tokens)

    def filter(self, text: str) -> str: 
        # Returns the input text with PII spans replaced by the class label in brackets, e.g. "My name is John" -> "My name is [PERSON]"
        spans = self.detect(text)
        filtered_text = text
        for span in sorted(spans, key=lambda s: s.start, reverse=True):
            filtered_text = filtered_text[:span.start] + f"[{span.label}]" + filtered_text[span.end:]
        return filtered_text
