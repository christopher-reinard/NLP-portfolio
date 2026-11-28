import time

from datasets import load_dataset

from src.safety_guardrails.services.inference import toxicity


def scores_and_labels(split) -> tuple[list[float], list[bool]]:
    started = time.time()
    scores = []
    for i, text in enumerate(split["text"]):
        scores.append(toxicity(text))
        if i % 500 == 0:
            print(f"{i}/{len(split)} texts, {time.time() - started:.0f} s", flush=True)
    return scores, [label == "OFFENSE" for label in split["binary"]]


def metrics(scores: list[float], labels: list[bool], threshold: float) -> dict[str, float]:
    tp = sum(s >= threshold and y for s, y in zip(scores, labels))
    fp = sum(s >= threshold and not y for s, y in zip(scores, labels))
    fn = sum(s < threshold and y for s, y in zip(scores, labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "P": precision,
        "R": recall,
        "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "FPR": fp / labels.count(False),
    }


def show(name: str, threshold: float, m: dict[str, float]) -> None:
    print(f"{name:<6} threshold {threshold:.2f}  " + "  ".join(f"{k} {v:.3f}" for k, v in m.items()), flush=True)


def main() -> None:
    data = load_dataset("philschmid/germeval18")
    train_scores, train_labels = scores_and_labels(data["train"])
    test_scores, test_labels = scores_and_labels(data["test"])

    thresholds = [t / 100 for t in range(5, 100, 5)]
    for t in thresholds:
        show("train", t, metrics(train_scores, train_labels, t))
    best = max(thresholds, key=lambda t: metrics(train_scores, train_labels, t)["F1"])
    print()
    show("test", 0.5, metrics(test_scores, test_labels, 0.5))
    show("test", best, metrics(test_scores, test_labels, best))


if __name__ == "__main__":
    main()
