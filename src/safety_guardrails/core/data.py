import json
from dataclasses import dataclass, field
from pathlib import Path

from src.safety_guardrails.core.spans import Span


@dataclass
class Example:
    text: str
    spans: list[Span] = field(default_factory=list)
    lang: str = ""
    source: str = ""


def read_jsonl(path: str | Path) -> list[Example]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            spans = [Span(s["start"], s["end"], s["label"]) for s in row["spans"]]
            examples.append(Example(row["text"], spans, row.get("lang", ""), row.get("source", "")))
    return examples


def write_jsonl(path: str | Path, examples: list[Example]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            row = {
                "text": ex.text,
                "lang": ex.lang,
                "source": ex.source,
                "spans": [{"start": s.start, "end": s.end, "label": s.label} for s in ex.spans],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
