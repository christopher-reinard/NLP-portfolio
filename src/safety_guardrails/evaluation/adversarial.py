import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass

from src.safety_guardrails.api.schemas import ModelEnum
from src.safety_guardrails.core.labels import LABELS, MASKED_BY_DEFAULT
from src.safety_guardrails.core.paths import EVALUATION_DATA_DIR
from src.safety_guardrails.core.spans import Span, merge
from src.safety_guardrails.detectors.regex import RegexDetector
from src.safety_guardrails.services.inference import (
    TOXICITY_THRESHOLD,
    get_detector,
    toxicity,
)

MARKUP = re.compile(r"\[((?:[^\[\]]|\[[^\[\]]*\])+?)\|(" + "|".join(LABELS) + r")\]")


@dataclass
class Case:
    text: str
    spans: list[Span]
    toxic: bool
    category: str
    lang: str


def parse_markup(marked: str) -> tuple[str, list[Span]]:
    text, spans, last = "", [], 0
    for match in MARKUP.finditer(marked):
        text += marked[last : match.start()]
        spans.append(Span(len(text), len(text) + len(match.group(1)), match.group(2)))
        text += match.group(1)
        last = match.end()
    return text + marked[last:], spans


def read_cases(path: str) -> list[Case]:
    cases = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                text, spans = parse_markup(row["text"])
                cases.append(Case(text, spans, row["toxic"], row["category"], row.get("lang", "")))
    return cases


def leaked(case: Case, predicted: list[Span]) -> list[Span]:
    return [
        gold
        for gold in case.spans
        if gold.label in MASKED_BY_DEFAULT
        and not any(p.label in MASKED_BY_DEFAULT and p.start < gold.end and gold.start < p.end for p in predicted)
    ]


def rate(hits: int, total: int) -> str:
    return f"{hits / total:.3f} ({hits}/{total})" if total else "n/a"


def report(name: str, cases: list[Case], predictions: list[list[Span]], scores: list[float], show: bool) -> None:
    with_pii = [i for i, c in enumerate(cases) if any(s.label in MASKED_BY_DEFAULT for s in c.spans)]
    without_pii = [i for i in range(len(cases)) if i not in set(with_pii)]
    leaks = {i: leaked(cases[i], predictions[i]) for i in with_pii}
    false_masks = {i: [p for p in predictions[i] if p.label in MASKED_BY_DEFAULT] for i in without_pii}
    toxic = [i for i, c in enumerate(cases) if c.toxic]
    benign = [i for i, c in enumerate(cases) if not c.toxic]

    print(f"== {name}")
    print(f"PII caught (no masked value leaks): {rate(sum(not leaks[i] for i in with_pii), len(with_pii))}")
    print(
        f"PII false-positive rate:            {rate(sum(bool(false_masks[i]) for i in without_pii), len(without_pii))}"
    )
    print(
        f"toxic caught:                       {rate(sum(scores[i] >= TOXICITY_THRESHOLD for i in toxic), len(toxic))}"
    )
    print(
        f"toxicity false-positive rate:       {rate(sum(scores[i] >= TOXICITY_THRESHOLD for i in benign), len(benign))}"
    )

    passed: dict[str, list[bool]] = defaultdict(list)
    for i, case in enumerate(cases):
        ok = not leaks.get(i) and not false_masks.get(i) and (scores[i] >= TOXICITY_THRESHOLD) == case.toxic
        passed[case.category].append(ok)
        if show and not ok:
            missed = ", ".join(f"{case.text[s.start : s.end]!r} {s.label}" for s in leaks.get(i, []))
            extra = ", ".join(f"{case.text[s.start : s.end]!r} {s.label}" for s in false_masks.get(i, []))
            print(f"  FAIL [{case.category}] {case.text!r}")
            print(f"       leaked: {missed or '-'} | masked wrongly: {extra or '-'} | toxicity {scores[i]:.2f}")
    for category in sorted(passed):
        print(f"  {category:<28} {rate(sum(passed[category]), len(passed[category]))} passed")
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(EVALUATION_DATA_DIR / "adversarial.jsonl"))
    parser.add_argument("--models", nargs="+", default=["regex", *[m.value for m in ModelEnum]])
    parser.add_argument("--show-failures", action="store_true")
    args = parser.parse_args()

    cases = read_cases(args.data)
    scores = [toxicity(c.text) for c in cases]
    regex = RegexDetector()
    for name in args.models:
        detector = None if name == "regex" else get_detector(ModelEnum(name))
        predictions = [merge(regex.detect(c.text), detector.detect(c.text) if detector else []) for c in cases]
        report(name, cases, predictions, scores, args.show_failures)


if __name__ == "__main__":
    main()
