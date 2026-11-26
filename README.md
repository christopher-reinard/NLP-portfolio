# NLP-portfolio
Repository for NLP class Project

Group Members and contribution


|Group Member     |Contribution             |
|-----------------|-------------------------|
|Svetlana Gorovaia|
|Lorenz Pfeifer   |
|Peter Möhle      |
|Christopher Kohar|PII and Safety Guardrails|

## How to Develop
```bash
uv sync
uv run fastapi dev
```

# How to run training pipeline:
1. Put your environment files in a config.env 

## Dataset Link

Used for playground.ipynb: https://www.kaggle.com/datasets/abhinavwalia95/entity-annotated-corpus


## Extra Notes for PII:
1. For Named Entity Recognition, dataset is list of tokens/words, then outputs a list of token classifications
2. The classifications are from 0 to n, each dataset has their own classification
3. The classifications usually have things like PERSON, ORG, LOC, MISC, (PROBLEM, TREATMENT, TEST) for medical
4. They can also have BIOES identifiers, since an entity can span multiple tokens
    - B = Beginning
    - I = Inside
    - E = End
    - O = Outside/Not an Entity
    - S = Single Token entity

## Dataset used: 
## PII guardrail: data and evaluation

    uv run python -m src.safety_guardrails.prepare_data

This downloads the sources from Hugging Face and writes `data/train.jsonl`, `data/dev.jsonl` and `data/test.jsonl` (not tracked by git). It uses seed 42, so the splits are identical on every machine.

To create a separate 80/10/10 train/dev/test split from `pii_company_terms_5k_en_de.jsonl` without downloading the other sources:

    uv run python -m src.safety_guardrails.prepare_data --company-terms-only

The files are written to `src/safety_guardrails/data/company_terms/{train,dev,test}.jsonl`. The regular preparation command also writes this separate dataset in addition to the combined splits. Pass these paths as `--train`, `--dev` and `--test` to `src.safety_guardrails.r_bilstm_train` to train on the company-terms dataset alone.

| Source | Language | Train | Dev | Test |
|---|---|---:|---:|---:|
| ai4privacy OpenPII 1M (synthetic) | de, en | 40,000 | 4,000 | 4,000 |
| GermEval 2014 | de | 24,000 | 2,200 | 5,100 |
| CoNLL-2003 | en | 14,041 | 3,250 | 3,453 |
| Company terms (synthetic, `resources/pii_company_terms_5k_en_de.jsonl`) | de, en | 4,035 | 449 | 516 |

OpenPII dev and test come from its validation split, GermEval and CoNLL use their own splits. The company-term texts are split by sentence template (80/10/10), so no template appears in two splits. GermEval and CoNLL are pre-tokenized, so their text is the tokens joined by single spaces.

### Data format

One JSON object per line. Spans are character offsets into `text`, `end` is exclusive.

```json
{"text": "Call Anna Schmidt at 0171 2345678", "lang": "en", "source": "openpii",
 "spans": [{"start": 5, "end": 17, "label": "PERSON"}, {"start": 21, "end": 33, "label": "PHONE"}]}
```

The adversarial set and the benign texts for the false-positive rate use the same format.

### Labels

Defined in `src/safety_guardrails/labels.py`. Detectors find every label; masking keeps `AGE`, `GENDER` and `TITLE` visible because answers often depend on them.

| Label | OpenPII | GermEval / CoNLL | Masked |
|---|---|---|---|
| `PERSON` | GIVENNAME, SURNAME | PER | yes |
| `LOCATION` | CITY | LOC | yes |
| `STREET` | STREET, BUILDINGNUM | | yes |
| `ZIPCODE` | ZIPCODE | | yes |
| `EMAIL` | EMAIL | | yes |
| `PHONE` | TELEPHONENUM | | yes |
| `ID_NUMBER` | IDCARDNUM, PASSPORTNUM, DRIVERLICENSENUM, SOCIALNUM, TAXNUM | | yes |
| `CREDIT_CARD` | CREDITCARDNUMBER | | yes |
| `DATE` | DATE | | yes |
| `AGE` | AGE | | no |
| `GENDER` | GENDER, SEX | | no |
| `TITLE` | TITLE | | no (honorifics such as Dr., Frau, Mr.) |
| `IBAN` | regex only | | yes |
| `COMPANY_TERM` | company-term data | | yes |
| `JOB_TITLE` | company-term data (`TITLE` that is not an honorific) | | yes |

ORG, MISC and OTH from GermEval and CoNLL become no label: OpenPII never marks organizations, so keeping them would contradict it. Adjacent OpenPII spans with the same label, such as a given name followed by a surname, are joined into one span.

### Detector contract

Every detector is a class with a no-argument constructor and one method:

```python
from src.safety_guardrails.spans import Span

class MyDetector:
    def detect(self, text: str) -> list[Span]: ...
```

`src.safety_guardrails.spans.merge` combines the output of several detectors; on overlap, the earlier list wins.

### Evaluation

    uv run python -m src.safety_guardrails.evaluate src.safety_guardrails.my_module:MyDetector --data data/test.jsonl

It prints precision, recall and F1 per label (exact span match), the overlap recall (share of gold spans touched by a prediction with the same label, useful for long `COMPANY_TERM` phrases), micro F1 per source and language, and the false-positive rate: the share of texts without masked PII in which the detector flags something that would be masked.

### Fine-tuned transformer

`train_transformer.py` fine-tunes `FacebookAI/xlm-roberta-base` for token classification on `data/train.jsonl`, keeps the checkpoint with the lowest dev loss and saves it to `models/xlmr-pii-v2` (not tracked by git). Character spans become BIO tags per subword token through the tokenizer's offset mapping; `TransformerDetector` maps the predictions back to character spans and strips punctuation at span edges.

    uv run python -m src.safety_guardrails.train_transformer
    uv run python -m src.safety_guardrails.evaluate src.safety_guardrails.transformer_detector:TransformerDetector --data data/dev.jsonl

`--limit 300 --epochs 1 --batch-size 4` runs a quick smoke test on a CPU. Converting the gold spans to tags and back reproduces 98.8% of them exactly; the rest are spans that end inside a subword token, which no token-level model can match exactly.

### API

    uv run fastapi dev

`POST /safety_guardrails/filter?model_selection=xlm-r` (or `xlm-r-v2`, `bilstm`; a dropdown in `/docs`) takes `{"input_string": "..."}` and returns the masked text, the masked entities with their placeholders, the detected attributes that stay visible (`AGE`, `GENDER`, `TITLE`), the toxicity score and the flags `pii` and `toxic` (score at least 0.5). Toxicity is the highest score over all sentences and two classifiers, `textdetox/xlmr-large-toxicity-classifier-v2` and `gravitee-io/distilbert-multilingual-toxicity-classifier`. IBANs (with checksum validation) and email addresses are found by regex, everything else by the selected model; on overlap the regex wins. The same value gets the same placeholder, e.g. `[PERSON_1]`.

`POST /safety_guardrails/proxy/v1/chat/completions` is an OpenAI-compatible proxy. It masks every message, forwards the request to `{X-Upstream-Base-Url}/chat/completions` (default `https://api.openai.com/v1`, or `PROXY_UPSTREAM_BASE_URL`) with the caller's `Authorization` header, and puts the original values back into the answer. `X-Guardrail-Model` selects the detector. Streaming is turned off. The response headers `X-Guardrail-Masked` and `X-Guardrail-Toxicity` report how many values were masked and the highest toxicity score.

Models are loaded from `models/xlmr-pii`, `models/xlmr-pii-v2` (trained with the company terms) and `models/r-bilstm-pii/version_0`.
