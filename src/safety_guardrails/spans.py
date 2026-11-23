from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str


class Detector(Protocol):
    def detect(self, text: str) -> list[Span]: ...


def overlaps(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def merge(*span_lists: list[Span]) -> list[Span]:
    kept: list[Span] = []
    for spans in span_lists:
        for span in spans:
            if not any(overlaps(span, other) for other in kept):
                kept.append(span)
    return sorted(kept, key=lambda s: (s.start, s.end))
