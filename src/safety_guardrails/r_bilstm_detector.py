import json
from pathlib import Path

import torch

from src.safety_guardrails.r_bilstm_model import LitBiLSTMCRF
from src.safety_guardrails.r_tokenization import BIO_TAGS, RTokenization
from src.safety_guardrails.spans import Span

DEFAULT_MODEL_DIR = "models/r-bilstm-pii"


def spans_from_predictions(
    text: str,
    offsets: list[tuple[int, int]],
    tag_ids: list[int],
) -> list[Span]:
    spans: list[Span] = []
    current: Span | None = None

    for (start, end), tag_id in zip(offsets, tag_ids):
        prefix, _, label = BIO_TAGS[tag_id].partition("-")
        if current and (prefix != "I" or label != current.label):
            spans.append(current)
            current = None
        if prefix == "B":
            current = Span(start, end, label)
        elif prefix == "I" and current:
            current = Span(current.start, end, current.label)

    if current:
        spans.append(current)
    return [span for span in spans if text[span.start : span.end].strip()]


class RBiLSTMDetector:
    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR):
        model_path = Path(model_dir)
        with open(model_path / "metadata.json", encoding="utf-8") as file:
            metadata = json.load(file)

        self.tokenization = RTokenization(
            str(model_path / "tokenizer"),
            max_length=int(metadata["max_length"]),
        )
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.model = LitBiLSTMCRF.load_from_checkpoint(
            model_path / "model.ckpt",
            map_location=self.device,
        ).to(self.device).eval()

    @torch.no_grad()
    def detect(self, text: str) -> list[Span]:
        encoded = self.tokenization.encode(text)
        input_ids = torch.tensor([encoded.input_ids], dtype=torch.long, device=self.device)
        lengths = torch.tensor([len(encoded.input_ids)], dtype=torch.long)
        tag_ids = self.model.model.predict(input_ids, lengths)[0]
        return spans_from_predictions(text, encoded.offsets, tag_ids)
    
    @torch.no_grad()
    def filter(self, text: str) -> str:
        # Returns the input text with PII spans replaced by the class label in brackets, e.g. "My name is John" -> "My name is [PERSON]"
        spans = self.detect(text)
        filtered_text = text
        for span in sorted(spans, key=lambda s: s.start, reverse=True):
            filtered_text = filtered_text[:span.start] + f"[{span.label}]" + filtered_text[span.end:]
        return filtered_text
