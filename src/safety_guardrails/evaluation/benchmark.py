import argparse
import statistics
import time
from pathlib import Path

from src.safety_guardrails.api.schemas import ModelEnum
from src.safety_guardrails.core.data import read_jsonl
from src.safety_guardrails.core.paths import SPLITS_DIR
from src.safety_guardrails.detectors.regex import RegexDetector
from src.safety_guardrails.services.inference import (
    get_detector,
    get_toxicity_models,
    toxicity,
)

MODEL_DIRS = {
    "regex": None,
    ModelEnum.BILSTM.value: "models/r-bilstm-pii",
    ModelEnum.XLM_R_V1.value: "models/xlmr-pii",
    ModelEnum.XLM_R.value: "models/xlmr-pii-v2",
}


def size_mb(path: str | None) -> float:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6 if path else 0.0


def timed(run, texts: list[str]) -> tuple[float, float]:
    run(texts[0])
    times = []
    for text in texts:
        started = time.perf_counter()
        run(text)
        times.append((time.perf_counter() - started) * 1000)
    return statistics.median(times), statistics.quantiles(times, n=20)[18]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(SPLITS_DIR / "dev.jsonl"))
    parser.add_argument("--n", type=int, default=200)
    args = parser.parse_args()

    examples = read_jsonl(args.data)
    texts = [ex.text for ex in examples[:: max(1, len(examples) // args.n)][: args.n]]
    print(f"{len(texts)} texts, mean length {statistics.mean(map(len, texts)):.0f} characters\n")
    print(f"{'component':<22}{'median ms':>10}{'p95 ms':>9}{'size MB':>9}")
    for name, path in MODEL_DIRS.items():
        detector = RegexDetector() if name == "regex" else get_detector(ModelEnum(name))
        median, p95 = timed(detector.detect, texts)
        print(f"{name:<22}{median:>10.1f}{p95:>9.1f}{size_mb(path):>9.0f}")
    toxicity_size = sum(
        p.numel() * p.element_size() for classifier, _ in get_toxicity_models() for p in classifier.model.parameters()
    )
    median, p95 = timed(toxicity, texts)
    print(f"{'toxicity (2 models)':<22}{median:>10.1f}{p95:>9.1f}{toxicity_size / 1e6:>9.0f}")


if __name__ == "__main__":
    main()
