from dataclasses import dataclass

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.safety_guardrails.core.labels import LABELS
from src.safety_guardrails.core.spans import Span

TRAINED_LABELS = list(LABELS)
BIO_TAGS = ["O"] + [f"{prefix}-{label}" for label in TRAINED_LABELS for prefix in ("B", "I")]
BIO_TAG_TO_ID = {tag: index for index, tag in enumerate(BIO_TAGS)}


@dataclass(frozen=True)
class TokenizedExample:
    input_ids: list[int]
    offsets: list[tuple[int, int]]
    labels: list[int]

# Converts character offsets to BIO tags for the BiLSTM model.
# If there are overlapping spans, the first one in the list takes precedence.
def tags_for_offsets(offsets: list[tuple[int, int]], spans: list[Span]) -> list[int]:
    tags: list[int] = []
    active: set[Span] = set()

    for start, end in offsets:
        if start == end:
            raise ValueError("Special tokens are not supported by the BiLSTM tokenizer")

        span = next((candidate for candidate in spans if start < candidate.end and candidate.start < end), None)
        if span is None:
            tags.append(BIO_TAG_TO_ID["O"])
        elif span in active:
            tags.append(BIO_TAG_TO_ID[f"I-{span.label}"])
        else:
            if span.label not in TRAINED_LABELS:
                raise ValueError(f"Unsupported label for BiLSTM: {span.label}")
            active.add(span)
            tags.append(BIO_TAG_TO_ID[f"B-{span.label}"])

    return tags

# Tokenizer for BiLSTM model
# We use XLMR tokenizer.
class RTokenization:
    def __init__(self, tokenizer_name: str, max_length: int = 512):
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

        if self.tokenizer.pad_token_id is None:
            raise ValueError("The tokenizer must define a pad token")

    @property
    def pad_token_id(self) -> int:
        return self.tokenizer.pad_token_id

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)

    def encode(self, text: str, spans: list[Span] | None = None) -> TokenizedExample:
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
        )
        input_ids = encoded["input_ids"]
        offsets = [tuple(offset) for offset in encoded["offset_mapping"]]

        if not input_ids:
            raise ValueError("Cannot encode an empty text")

        labels = tags_for_offsets(offsets, spans or [])
        return TokenizedExample(input_ids, offsets, labels)

    def save_pretrained(self, path: str) -> None:
        self.tokenizer.save_pretrained(path)