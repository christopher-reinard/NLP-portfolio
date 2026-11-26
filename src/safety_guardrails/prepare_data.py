import argparse
import random
import re
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfFileSystem

from src.safety_guardrails.data import Example, read_jsonl, write_jsonl
from src.safety_guardrails.labels import NER_TO_LABEL, OPENPII_TO_LABEL
from src.safety_guardrails.spans import Span

SEED = 42
LANGS = ("de", "en")
OPENPII_TRAIN_PER_LANG = 20_000
OPENPII_EVAL_PER_LANG = 2_000
OPENPII_PARQUET = "datasets/ai4privacy/pii-masking-openpii-1m@refs%2Fconvert%2Fparquet/default/{split}/*.parquet"
GERMEVAL = "GermanT5/germeval2014"
CONLL = "lhoestq/conll2003"
CONLL_TAGS = ("O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC")
COMPANY_TERMS_INPUT = Path(__file__).parent / "data" / "pii_company_terms_5k_en_de.jsonl"
COMPANY_TERMS_OUTPUT = Path(__file__).parent / "data" / "company_terms"


def trim(text: str, span: Span) -> Span:
    value = text[span.start : span.end]
    start = span.start + len(value) - len(value.lstrip())
    return Span(start, start + len(value.strip()), span.label)


def join_adjacent(text: str, spans: list[Span]) -> list[Span]:
    joined: list[Span] = []
    for span in sorted(spans, key=lambda s: s.start):
        prev = joined[-1] if joined else None
        if prev and prev.label == span.label and re.fullmatch(r"\s*", text[prev.end : span.start]):
            joined[-1] = Span(prev.start, span.end, span.label)
        else:
            joined.append(span)
    return joined


def load_openpii(split: str) -> list[Example]:
    fs = HfFileSystem()
    examples = []
    for path in sorted(fs.glob(OPENPII_PARQUET.format(split=split))):
        table = pq.read_table(
            path,
            filesystem=fs,
            columns=["source_text", "privacy_mask", "language"],
            filters=pc.field("language").isin(LANGS),
        )
        for row in table.to_pylist():
            text = row["source_text"]
            spans = [
                trim(text, Span(m["start"], m["end"], OPENPII_TO_LABEL[m["label"]]))
                for m in row["privacy_mask"]
                if m["label"] in OPENPII_TO_LABEL
            ]
            examples.append(Example(text, join_adjacent(text, spans), row["language"], "openpii"))
    return examples


def sample_per_lang(examples: list[Example], n: int, rng: random.Random) -> list[Example]:
    sampled = []
    for lang in LANGS:
        pool = [ex for ex in examples if ex.lang == lang]
        sampled += rng.sample(pool, min(n, len(pool)))
    return sampled


def from_bio(tokens: list[str], tags: list[str], lang: str, source: str) -> Example:
    text = " ".join(tokens)
    spans: list[Span] = []
    offset = 0
    current: Span | None = None
    for token, tag in zip(tokens, tags):
        start, end = offset, offset + len(token)
        offset = end + 1
        prefix, _, kind = tag.partition("-")
        label = NER_TO_LABEL.get(kind)
        if current and (prefix != "I" or label != current.label):
            spans.append(current)
            current = None
        if label and prefix == "B":
            current = Span(start, end, label)
        elif label and current:
            current = Span(current.start, end, label)
    if current:
        spans.append(current)
    return Example(text, spans, lang, source)


def load_ner(name: str, split: str, lang: str, source: str, tag_names: tuple[str, ...] | None = None) -> list[Example]:
    ds = load_dataset(name, split=split)
    tag_names = tag_names or tuple(ds.features["ner_tags"].feature.names)
    return [from_bio(row["tokens"], [tag_names[t] for t in row["ner_tags"]], lang, source) for row in ds]


def add_company_terms(path: Path = COMPANY_TERMS_INPUT) -> dict[str, list[Example]]:
    examples = read_jsonl(path)
    if not examples:
        raise ValueError(f"No examples found in {path}")

    by_lang = {lang: [] for lang in LANGS}
    for example in examples:
        if example.lang not in by_lang:
            raise ValueError(f"Unsupported language {example.lang!r} in {path}")
        by_lang[example.lang].append(example)

    rng = random.Random(SEED)
    splits = {name: [] for name in ("train", "dev", "test")}
    for lang in LANGS:
        examples_for_lang = by_lang[lang]
        rng.shuffle(examples_for_lang)
        train_end = int(len(examples_for_lang) * 0.8)
        dev_end = int(len(examples_for_lang) * 0.9)
        splits["train"].extend(examples_for_lang[:train_end])
        splits["dev"].extend(examples_for_lang[train_end:dev_end])
        splits["test"].extend(examples_for_lang[dev_end:])

    for examples_for_split in splits.values():
        rng.shuffle(examples_for_split)
    return splits


def write_company_terms(splits: dict[str, list[Example]], output_dir: Path) -> None:
    for name, examples in splits.items():
        path = output_dir / f"{name}.jsonl"
        write_jsonl(path, examples)
        print(f"{path}: {len(examples)} examples")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--company-terms-only",
        action="store_true",
        help="write only the company-terms dataset without downloading other datasets",
    )
    parser.add_argument("--company-terms-output", type=Path, default=COMPANY_TERMS_OUTPUT)
    args = parser.parse_args()

    company_terms = add_company_terms()
    if args.company_terms_only:
        write_company_terms(company_terms, args.company_terms_output)
        return

    rng = random.Random(SEED)

    openpii_train = sample_per_lang(load_openpii("train"), OPENPII_TRAIN_PER_LANG, rng)
    openpii_eval = sample_per_lang(load_openpii("validation"), 2 * OPENPII_EVAL_PER_LANG, rng)
    rng.shuffle(openpii_eval)
    openpii_dev, openpii_test = openpii_eval[: len(openpii_eval) // 2], openpii_eval[len(openpii_eval) // 2 :]

    splits = {
        "train": openpii_train
        + load_ner(GERMEVAL, "train", "de", "germeval14")
        + load_ner(CONLL, "train", "en", "conll2003", CONLL_TAGS),
        "dev": openpii_dev
        + load_ner(GERMEVAL, "validation", "de", "germeval14")
        + load_ner(CONLL, "validation", "en", "conll2003", CONLL_TAGS),
        "test": openpii_test
        + load_ner(GERMEVAL, "test", "de", "germeval14")
        + load_ner(CONLL, "test", "en", "conll2003", CONLL_TAGS),
    }
    for name, examples in splits.items():
        rng.shuffle(examples)
        write_jsonl(f"data/{name}.jsonl", examples)
        print(f"{name}: {len(examples)} examples")
    write_company_terms(company_terms, args.company_terms_output)


if __name__ == "__main__":
    main()
