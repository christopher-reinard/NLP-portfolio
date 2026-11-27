import argparse
import json
import re

DOC_LABELS = {"NAME": "PERSON", "PLACE": "LOCATION", "MAIL": "EMAIL", "PHONE": "PHONE", "IBAN": "IBAN"}
MARKDOWN_LINK = re.compile(r"(?<!\\)\[([^\]]*)\]\([^)]*\)")
TOXIC_TAG = re.compile(r"\s*#\s?toxic\s*$")
DOC_SPAN = re.compile(r"\[((?:[^\[\]]|\[[^\[\]]*\])+?)\|(" + "|".join(DOC_LABELS) + r")\]")


def convert(source: str) -> list[dict]:
    cases, category = [], ""
    for raw in source.splitlines():
        line = re.sub(r"\\(.)", r"\1", MARKDOWN_LINK.sub(r"\1", raw)).strip()
        if line.startswith("#"):
            category = line.lstrip("# ").strip().lower().replace(" ", "_")
            continue
        if not line.startswith("-") or not line[1:].strip():
            continue
        text = line[1:].strip()
        toxic = bool(TOXIC_TAG.search(text))
        text = TOXIC_TAG.sub("", text)
        text = DOC_SPAN.sub(lambda m: f"[{m.group(1)}|{DOC_LABELS[m.group(2)]}]", text)
        cases.append({"text": text, "toxic": toxic, "category": category})
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="the adversarial Google Doc exported as Markdown")
    parser.add_argument("--out", default="eval/adversarial.jsonl")
    args = parser.parse_args()

    with open(args.source, encoding="utf-8") as f:
        cases = convert(f.read())
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    print(f"{len(cases)} cases written to {args.out}")


if __name__ == "__main__":
    main()
