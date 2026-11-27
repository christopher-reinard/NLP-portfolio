from dataclasses import dataclass, field

from src.safety_guardrails.labels import MASKED_BY_DEFAULT
from src.safety_guardrails.spans import Span


@dataclass
class Mapping:
    placeholders: dict[str, str] = field(default_factory=dict)

    def placeholder_for(self, label: str, value: str) -> str:
        for placeholder, known in self.placeholders.items():
            if known == value and placeholder.startswith(f"[{label}_"):
                return placeholder
        count = sum(p.startswith(f"[{label}_") for p in self.placeholders) + 1
        placeholder = f"[{label}_{count}]"
        self.placeholders[placeholder] = value
        return placeholder


@dataclass
class MaskedSpan:
    start: int
    end: int
    label: str
    placeholder: str


def mask(text: str, spans: list[Span], mapping: Mapping) -> tuple[str, list[MaskedSpan]]:
    masked: list[MaskedSpan] = []
    for span in sorted(spans, key=lambda s: s.start):
        if span.label in MASKED_BY_DEFAULT:
            placeholder = mapping.placeholder_for(span.label, text[span.start : span.end])
            masked.append(MaskedSpan(span.start, span.end, span.label, placeholder))
    parts, cursor = [], 0
    for m in masked:
        parts += [text[cursor : m.start], m.placeholder]
        cursor = m.end
    parts.append(text[cursor:])
    return "".join(parts), masked


def unmask(text: str, mapping: Mapping) -> str:
    # Longest first, otherwise [PERSON_1] would also replace the start of [PERSON_10].
    for placeholder, value in sorted(mapping.placeholders.items(), key=lambda item: -len(item[0])):
        text = text.replace(placeholder, value)
    return text
