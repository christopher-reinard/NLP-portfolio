import argparse
import importlib
from collections import Counter, defaultdict

from src.safety_guardrails.core.data import Example, read_jsonl
from src.safety_guardrails.core.labels import MASKED_BY_DEFAULT
from src.safety_guardrails.core.paths import EVALUATION_DATA_DIR
from src.safety_guardrails.core.spans import Detector, Span


def load_detector(target: str, dir: str | None = None) -> Detector:
    module_name, _, attr = target.partition(":")
    detector_class = getattr(importlib.import_module(module_name), attr)
    return detector_class(dir) if dir else detector_class()


def f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f

# Evaluate a detector on a list of examples and print the results.
# TP is counted if the predicted span matches the gold span exactly, 
# FP if the predicted span is not in the gold spans
# FN if the gold span is not in the predicted spans.
def evaluate(examples: list[Example], predictions: list[list[Span]]) -> None:
    tp, fp, fn, touched = Counter(), Counter(), Counter(), Counter()
    groups: dict[str, Counter] = defaultdict(Counter)
    clean = flagged = 0
    for ex, pred in zip(examples, predictions):
        gold, predicted = set(ex.spans), set(pred)
        group = groups[f"{ex.source}/{ex.lang}"]
        for span in gold & predicted:
            tp[span.label] += 1
            group["tp"] += 1
        for span in predicted - gold:
            fp[span.label] += 1
            group["fp"] += 1
        for span in gold - predicted:
            fn[span.label] += 1
            group["fn"] += 1
        for span in gold:
            touched[span.label] += any(
                p.label == span.label and p.start < span.end and span.start < p.end for p in pred
            )
        if not any(s.label in MASKED_BY_DEFAULT for s in gold):
            clean += 1
            flagged += any(s.label in MASKED_BY_DEFAULT for s in predicted)

    print(f"{'label':<14}{'P':>8}{'R':>8}{'F1':>8}{'R overlap':>11}{'support':>10}")
    for label in sorted(tp.keys() | fp.keys() | fn.keys()):
        p, r, f = f1(tp[label], fp[label], fn[label])
        support = tp[label] + fn[label]
        overlap = touched[label] / support if support else 0.0
        print(f"{label:<14}{p:>8.3f}{r:>8.3f}{f:>8.3f}{overlap:>11.3f}{support:>10}")
    p, r, f = f1(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    print(f"{'micro':<14}{p:>8.3f}{r:>8.3f}{f:>8.3f}{sum(tp.values()) + sum(fn.values()):>10}\n")

    for name in sorted(groups):
        c = groups[name]
        print(f"{name:<24} micro F1 {f1(c['tp'], c['fp'], c['fn'])[2]:.3f}")
    if clean:
        print(f"\nfalse-positive rate: {flagged / clean:.3f} ({flagged} of {clean} texts without PII flagged)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("detector", help="module:ClassName, e.g. src.safety_guardrails.detectors.regex:RegexDetector")
    parser.add_argument("--model-dir", help="model directory, if the detector should not use its default")
    parser.add_argument("--data", default=str(EVALUATION_DATA_DIR / "smoke.jsonl"))
    args = parser.parse_args()

    detector = load_detector(args.detector, dir=args.model_dir)
    examples = read_jsonl(args.data)
    evaluate(examples, [detector.detect(ex.text) for ex in examples])


if __name__ == "__main__":
    main()
