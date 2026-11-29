import json
from pathlib import Path

import torch

from src.safety_guardrails.core.spans import Span
from src.safety_guardrails.detectors.bilstm.model import LitBiLSTMCRF
from src.safety_guardrails.detectors.bilstm.tokenization import RTokenization

DEFAULT_MODEL_DIR = "models/r-bilstm-pii/version_0"

# Returns the spans of the text that is predicted (from pred to data)
def spans_from_predictions(
    text: str,
    offsets: list[tuple[int, int]],
    tag_ids: list[int],
    tags: dict[int, str],
) -> list[Span]:
    spans: list[Span] = []
    current: Span | None = None

    for (start, end), tag_id in zip(offsets, tag_ids):
        prefix, _, label = tags[tag_id].partition("-")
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
        self.tags = {index: tag for tag, index in metadata["tag2index"].items()}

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
        return spans_from_predictions(text, encoded.offsets, tag_ids, self.tags)
