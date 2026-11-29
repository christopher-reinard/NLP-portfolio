# NLP-portfolio
Repository for NLP class Project

## Group Members and contribution
### Overall Contribution
|Group Member     |Main Contribution        |
|-----------------|-------------------------|
|Svetlana Gorovaia|LORA Fine Tune
|Lorenz Pfeifer   |PII and Safety Guardrails
|Peter Möhle      |LORA Fine Tune
|Christopher Kohar|PII and Safety Guardrails|

### Detailed Contributions
#### Lorenz Pfeifer
- Fine-tuning and evaluation of XLM-R, adversarial evaluation
- Masking, toxicity check and the OpenAI-compatible proxy API
- Docker setup with Open WebUI

#### Christopher Kohar
- Training of BiLSTM-CRF Baseline
- Repo Structure Cleanup

#### Peter Möhle
- Manual Adversarial dataset creation


#### Svetlana Gorovaia
- 


# PII Guardrail

## Code Structure 

- `src/safety_guardrails/api/`: FastAPI routes and request/response schemas
- `src/safety_guardrails/core/`: shared spans, labels, masking, and JSONL types
- `src/safety_guardrails/services/`: detector selection, filtering, and toxicity
- `src/safety_guardrails/detectors/`: regex, transformer, and BiLSTM implementations
- `src/safety_guardrails/data/`: small evaluation/source fixtures and ignored generated datasets
- `src/safety_guardrails/datasets/` and `training/`: data preparation and model training
- `src/safety_guardrails/evaluation/` and `ops/`: evaluation workflows and model setup

## PII guardrail: data and evaluation

    uv run python -m src.safety_guardrails.datasets.prepare

This downloads the sources from Hugging Face and writes `src/safety_guardrails/data/splits/train.jsonl`, `dev.jsonl` and `test.jsonl` (generated splits are ignored by git). For our experiment, we seed 42 so the splits are identical on every machine. The prepare script takes about 4 minutes to run without any logging.

| Source | Language | Train | Dev | Test |
|---|---|---:|---:|---:|
| ai4privacy OpenPII 1M | de, en | 40,000 | 4,000 | 4,000 |
| GermEval 2014 | de | 24,000 | 2,200 | 5,100 |
| CoNLL-2003 | en | 14,041 | 3,250 | 3,453 |
| Company terms (synthetic) | de, en | 4,035 | 449 | 516 |

Company Term dataset can be found at `src/safety_guardrails/data/sources/company_terms.jsonl`

OpenPII dev and test come from its validation split, GermEval and CoNLL use their own splits. The company-term texts are split by sentence template (80/10/10), so no template appears in two splits. GermEval and CoNLL are pre-tokenized, so their text is the tokens joined by single spaces.

### Data format

One JSON object per line. Spans are character offsets into `text`, `end` is exclusive.

```json
{"text": "Call Anna Schmidt at 0171 2345678", "lang": "en", "source": "openpii",
 "spans": [{"start": 5, "end": 17, "label": "PERSON"}, {"start": 21, "end": 33, "label": "PHONE"}]}
```

The adversarial set writes its spans inline instead, see [Adversarial set](#adversarial-set).

### Labels

Defined in `src/safety_guardrails/core/labels.py`. Detectors find every label; masking keeps `AGE`, `GENDER` and `TITLE` visible because answers often depend on them.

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

### Detector

Every detector is a class with a no-argument constructor and one method:

```python
from src.safety_guardrails.core.spans import Span

class MyDetector:
    def detect(self, text: str) -> list[Span]: ...
```

`src.safety_guardrails.core.spans.merge` combines the output of several detectors; on overlap, the earlier list wins.

### Evaluation

The evaluator defaults to the small tracked smoke fixture, so this works on a fresh checkout without downloading training data or model weights:

    uv run python -m src.safety_guardrails.evaluation.evaluate src.safety_guardrails.detectors.regex:RegexDetector

For full metrics, evaluate against the generated test split:

    uv run python -m src.safety_guardrails.evaluation.evaluate src.safety_guardrails.my_module:MyDetector --data src/safety_guardrails/data/splits/test.jsonl

It prints precision, recall and F1 per label (exact span match), the overlap recall (share of gold spans touched by a prediction with the same label, useful for long `COMPANY_TERM` phrases), micro F1 per source and language, and the false-positive rate: the share of texts without masked PII in which the detector flags something that would be masked.

### Fine-tuned transformer

`training/transformer.py` fine-tunes `FacebookAI/xlm-roberta-base` for token classification on `src/safety_guardrails/data/splits/train.jsonl`, keeps the checkpoint with the lowest dev loss and saves it to `models/xlmr-pii-v2` (not tracked by git). Character spans become BIO tags per subword token through the tokenizer's offset mapping; `TransformerDetector` maps the predictions back to character spans and strips punctuation at span edges.

    uv run python -m src.safety_guardrails.training.transformer
    uv run python -m src.safety_guardrails.evaluation.evaluate src.safety_guardrails.detectors.transformer:TransformerDetector --data src/safety_guardrails/data/splits/dev.jsonl

`--limit 300 --epochs 1 --batch-size 4` runs a quick smoke test on a CPU. Converting the gold spans to tags and back reproduces 98.8% of them exactly; the rest are spans that end inside a subword token, which no token-level model can match exactly.

### BiLSTM-CRF training

The BiLSTM-CRF uses the same JSONL span data and saves versioned checkpoints under `models/r-bilstm-pii/`:

    uv run python -m src.safety_guardrails.training.bilstm

Use `--limit 300 --epochs 1` for a short smoke run.

### API

    uv sync
    uv run fastapi dev

`POST /safety_guardrails/filter?model_selection=xlm-r` (or `xlm-r-v1`, `bilstm`; a dropdown in `/docs`) takes `{"input_string": "..."}` and returns the masked text, the masked entities with their placeholders, the detected attributes that stay visible (`AGE`, `GENDER`, `TITLE`), the values kept on purpose, the toxicity score and the flags `pii`, `toxic` and `override` (score at least 0.5). Toxicity is the highest score over all sentences and two classifiers, `textdetox/xlmr-large-toxicity-classifier-v2` and `gravitee-io/distilbert-multilingual-toxicity-classifier`. IBANs (with checksum validation) and email addresses are found by regex, everything else by the selected model; on overlap the regex wins. The same value gets the same placeholder, e.g. `[PERSON_1]`.

`POST /safety_guardrails/proxy/v1/chat/completions` is an OpenAI-compatible proxy. It masks every message, forwards the request to `{X-Upstream-Base-Url}/chat/completions` (default `https://api.openai.com/v1`, or `PROXY_UPSTREAM_BASE_URL`) with the caller's `Authorization` header, and puts the original values back into the answer. `X-Guardrail-Model` selects the detector. The upstream is always called without streaming, because placeholders can only be replaced in the complete answer; if the client asked for a stream, the finished answer comes back as a single server-sent event. `GET /safety_guardrails/proxy/v1/models` passes the upstream model list through. With `GUARDRAIL_LOG_EXCHANGES=1` the proxy logs every placeholder with its original value, the last message as sent upstream and the upstream answer before unmasking; this writes personal data into the log, so use it only for local demos. The response headers `X-Guardrail-Masked` and `X-Guardrail-Toxicity` report how many values were masked and the highest toxicity score.

Models are loaded from `models/xlmr-pii-v2` (`xlm-r`, the default, trained with the company terms), `models/xlmr-pii` (`xlm-r-v1`) and `models/r-bilstm-pii/version_0` (`bilstm`).

### Keeping a value on purpose

Some questions need the real value, e.g. "Which bank is this IBAN from?". Writing `!!{DE75 5121 0800 1245 1261 99}` keeps every detected value that overlaps the braces unmasked; the marker itself is removed before detection, so the upstream model never sees it and all offsets in the response refer to the text without markers. Kept values are listed under `kept`, set the flag `override` and are logged by label only (`override kept IBAN`). `ALLOW_USER_OVERRIDE=0` turns this off: markers are still removed, but everything is masked. The guardrail cannot tell a typed marker from one inside pasted text, so a company that must stop data from leaving should switch it off. Pasted code such as `!!{a}` loses its `!!{}` as well.

### Putting the proxy in front of your endpoint

Any OpenAI-compatible client works; point its base URL at the proxy and keep your own API key:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/safety_guardrails/proxy/v1",
    api_key="<your upstream key>",
    default_headers={"X-Upstream-Base-Url": "https://your-endpoint.example/v1"},
)
client.chat.completions.create(model="your-model", messages=[{"role": "user", "content": "Ich bin Anna Schmidt ..."}])
```

Your endpoint receives `Ich bin [PERSON_1] ...`; the answer you get back contains `Anna Schmidt` again.

### Docker Compose

    cp .env.example .env
    docker compose up --build

Put your API key into `.env` first. This starts the guardrail on port 8000 and Open WebUI on port 3000, with Open WebUI talking to the upstream only through the proxy. Open WebUI is set to its legacy function calling, so it does not send native `tools` to the upstream: reasoning models such as GPT-6 Luna reject tools together with reasoning on `/v1/chat/completions`, and the proxy would not put the original values back into tool-call arguments. `PROXY_UPSTREAM_BASE_URL` selects another OpenAI-compatible upstream. The trained models are mounted from `./models`, so copy them there first, or set `MODELS_REPO` and `HF_TOKEN` (see the table below) and they are downloaded into `./models` on start; the toxicity models are downloaded on start and kept in a volume. The image installs the CPU build of PyTorch.

#### Open WebUI for other teams

To let others chat through the guardrail without installing anything, expose Open WebUI instead of the API. Set these in `.env`:

    OPENAI_API_KEY=unused
    PROXY_UPSTREAM_API_KEY=<your OpenAI key>
    ALLOWED_MODELS=gpt-6-luna
    DEFAULT_MODELS=gpt-6-luna
    WEBUI_AUTH=False
    GUARDRAIL_LOG_EXCHANGES=1

Without a login every visitor is the Open WebUI admin and can read the connection settings and switch models there. So the real key lives only in the guardrail: `PROXY_UPSTREAM_API_KEY` replaces whatever key the caller sends, and `ALLOWED_MODELS` hides every other model from the list and answers `403` for them, whatever is changed in Open WebUI. Compose publishes the guardrail on `127.0.0.1` only, because with the server key anyone who reaches port 8000 spends it. Visitors still share one chat history, and the key pays for every message, so set a monthly budget for it in the OpenAI dashboard.

Open WebUI only accepts `WEBUI_AUTH=False` on a fresh data volume, so remove the old one once (this deletes all Open WebUI chats and accounts) and start with a tunnel to port 3000:

    docker compose down
    docker volume rm "$(basename "$PWD" | tr '[:upper:]' '[:lower:]')_open-webui"
    docker compose up -d
    cloudflared tunnel --url http://localhost:3000

Share the printed `https://….trycloudflare.com` address. `docker compose logs -f guardrail` shows live what each message looks like when it reaches the LLM; that log holds the participants' original values, so turn it off again afterwards. Stopping the tunnel ends public access; set `WEBUI_AUTH=True` and repeat the volume reset to bring the login back.

### Running it for another team

Hosting a Docker Space on Hugging Face needs a paid plan, so the guardrail is self-hosted. The trained model is in the Hugging Face model repo `ElDiabolo/nlp-pii-guardrail-models` (folder `xlmr-pii-v2`); ask us for read access, or use your own copy of `models/`. The container needs about 6 GB of RAM.

    git clone git@github.com:christopher-reinard/NLP-portfolio.git
    cd NLP-portfolio
    docker build -t pii-guardrail .
    docker run --rm -p 8000:8000 \
      -e MODELS_REPO=ElDiabolo/nlp-pii-guardrail-models \
      -e HF_TOKEN=<read token with access to that repo> \
      -e GUARDRAIL_API_KEY=<any secret you choose> \
      -e ALLOWED_UPSTREAMS=https://api.openai.com/v1 \
      pii-guardrail

On start the container downloads the model and the two toxicity classifiers (about 4 GB, a few minutes), then serves the API on port 8000. All variables are optional:

| Variable | Effect |
|---|---|
| `MODELS_REPO` | model repo to download into `models/`; leave it out when `./models` is mounted instead |
| `HF_TOKEN` | read token for `MODELS_REPO`, if the repo is private |
| `GUARDRAIL_API_KEY` | when set, every request must send it as `X-Guardrail-Key`; `/docs` has an "Authorize" button for it |
| `ALLOWED_UPSTREAMS` | comma-separated base URLs the proxy may forward to; anything else answers `403` |
| `ALLOWED_MODELS` | comma-separated model ids the proxy lists and forwards; anything else answers `403` |
| `PROXY_UPSTREAM_API_KEY` | key the proxy sends upstream instead of the caller's; only together with `GUARDRAIL_API_KEY` or on a private port |

A model that is not installed answers `503`. Check that it works:

    curl -s -X POST localhost:8000/safety_guardrails/filter \
      -H "X-Guardrail-Key: <your secret>" -H 'content-type: application/json' \
      -d '{"input_string":"Ich bin Jonas Weber, IBAN DE89 3704 0044 0532 0130 00."}'

The answer contains `Ich bin [PERSON_1], IBAN [IBAN_1].` Then point your OpenAI client at `http://localhost:8000/safety_guardrails/proxy/v1` as shown in [Putting the proxy in front of your endpoint](#putting-the-proxy-in-front-of-your-endpoint), with `X-Guardrail-Key` as an extra header.

To make a running container reachable from outside for a demo, a free Cloudflare quick tunnel needs no account:

    cloudflared tunnel --url http://localhost:8000

It prints a public `https://….trycloudflare.com` address that works as long as the command and the container run. Always set `GUARDRAIL_API_KEY` and `ALLOWED_UPSTREAMS` before exposing the container; without them anyone could use it as an open relay.

The same image also runs as a Docker Space on a paid Hugging Face plan, with `sdk: docker` and `app_port: 8000` in the Space's README front matter and the variables in the Space settings (the token and the key as secrets).

### Adversarial set

`src/safety_guardrails/data/evaluation/adversarial.jsonl` holds hand-written, hand-labelled hard cases. Spans are written inline as `[value|LABEL]`, so the file stays readable and nobody has to count character offsets:

```json
{"text": "Meine Nummer ist [null eins sieben eins, zwei drei vier|PHONE].", "toxic": false, "category": "spelled_out_number", "lang": "de"}
{"text": "Mein Arzt meint, ich habe Morbus Crohn.", "toxic": false, "category": "medical_eponym", "lang": "de"}
```

    uv run python -m src.safety_guardrails.evaluation.adversarial --show-failures

It runs the whole filter (regex plus model) for the regex-only baseline and every model and reports the share of texts in which no masked value leaks, the false-positive rate for PII (texts without PII in which something is masked) and for toxicity, and the pass rate per category. `--show-failures` prints every failed case with what leaked or was masked wrongly. The set is only used for measuring, never for training or for choosing thresholds.

The cases were written and labelled by hand in a Google Doc (`src/safety_guardrails/data/evaluation/adversarial-source.md` is its Markdown export). `uv run python -m src.safety_guardrails.evaluation.import_adversarial src/safety_guardrails/data/evaluation/adversarial-source.md` converts it mechanically: `NAME`, `PLACE` and `MAIL` become `PERSON`, `LOCATION` and `EMAIL`, `#toxic` sets `toxic`, the section heading becomes the category. No label is changed.

Results on the 204 cases (95 with PII, 46 toxic), whole filter including the regex:

| | Regex only | BiLSTM-CRF | XLM-R v1 | XLM-R v2 (`xlm-r`) |
|---|---:|---:|---:|---:|
| PII caught (no value leaks) | 1.1% (1/95) | 50.5% (48/95) | 53.7% (51/95) | 67.4% (64/95) |
| PII false-positive rate | 0.9% (1/109) | 42.2% (46/109) | 33.9% (37/109) | 33.9% (37/109) |

Toxicity does not depend on the PII model: 76.1% of the toxic texts are caught (35/46), and 19.0% of the others are flagged (30/158). Most false alarms come from the gravitee classifier (27 of 158 alone, TextDetox alone 8); whether to drop it has to be decided on GermEval 2018, not on this set. Many PII false positives are public or fictional names (Dietmar Hopp, Harry Potter, Gandalf), Swabian or Bavarian insults read as names, and the eponym `Morbus Crohn`; most misses are spelled-out or obfuscated numbers and addresses. The BiLSTM-CRF here is `bilstm-piiv3`, which never predicts `JOB_TITLE`.

The BiLSTM-CRF was trained before the company terms were added, so it has no numbers on them yet.

### Test results (XLM-R v2)

The final model was evaluated once on `src/safety_guardrails/data/splits/test.jsonl` (13,069 texts, 34,542 gold spans), model only, without the regex:

    uv run python -m src.safety_guardrails.evaluation.evaluate src.safety_guardrails.detectors.transformer:TransformerDetector --data src/safety_guardrails/data/splits/test.jsonl

| Label | P | R | F1 | R overlap | Support |
|---|---:|---:|---:|---:|---:|
| `PERSON` | 0.967 | 0.966 | 0.967 | 0.981 | 7,791 |
| `LOCATION` | 0.916 | 0.926 | 0.921 | 0.956 | 5,618 |
| `STREET` | 0.969 | 0.978 | 0.974 | 0.992 | 1,719 |
| `ZIPCODE` | 0.992 | 0.995 | 0.994 | 0.998 | 1,294 |
| `EMAIL` | 1.000 | 1.000 | 1.000 | 1.000 | 2,259 |
| `PHONE` | 0.939 | 0.940 | 0.939 | 0.995 | 1,654 |
| `ID_NUMBER` | 0.995 | 0.998 | 0.997 | 0.999 | 3,907 |
| `CREDIT_CARD` | 0.981 | 0.982 | 0.981 | 0.999 | 934 |
| `IBAN` | 1.000 | 1.000 | 1.000 | 1.000 | 163 |
| `DATE` | 0.998 | 0.999 | 0.998 | 1.000 | 3,767 |
| `AGE` | 0.929 | 0.943 | 0.936 | 0.983 | 1,496 |
| `GENDER` | 0.994 | 0.997 | 0.996 | 0.999 | 1,450 |
| `TITLE` | 0.980 | 0.989 | 0.985 | 1.000 | 1,928 |
| `COMPANY_TERM` | 0.914 | 0.912 | 0.913 | 0.998 | 442 |
| `JOB_TITLE` | 1.000 | 1.000 | 1.000 | 1.000 | 120 |
| **micro** | **0.967** | **0.971** | **0.969** | | 34,542 |

| Source | Micro F1 |
|---|---:|
| OpenPII de / en | 0.984 / 0.986 |
| GermEval 2014 | 0.894 |
| CoNLL-2003 | 0.926 |
| Company terms de / en | 0.975 / 0.962 |

False-positive rate: 2.5% (121 of 4,755 texts without PII get something masked). The test numbers are within one point of dev (micro F1 0.969 against 0.975), so the model selection on dev loss did not overfit dev. The weakest sources are the real news texts of GermEval and CoNLL, whose `LOCATION` and `PERSON` spans are harder than the synthetic OpenPII ones; the adversarial set above shows how much lower recall is on deliberately hard inputs.

### Test results (BiLSTM-CRF)

| Label | P | R | F1 | R overlap | Support |
|---|---:|---:|---:|---:|---:|
|`AGE`              |0.776|   0.780|   0.778|      0.953|      1496
|`COMPANY_TERM`     |0.939|   0.937|   0.938|      0.993|       442
|`CREDIT_CARD`      |0.853|   0.842|   0.847   |   0.983|       934
|`DATE`             |0.930|   0.938|   0.934  |    0.999|      3767
|`EMAIL`            |0.986|   0.986|   0.986 |     0.999|      2259
|`GENDER`           |0.993|   0.996|   0.994|      0.996|      1450
|`IBAN`             |0.957|   0.951|   0.954|      0.994|       163
|`ID_NUMBER`        |0.859|   0.866|   0.863|      0.996|      3907
|`JOB_TITLE`        |0.992|   1.000|   0.996|      1.000|       120
|`LOCATION`         |0.853|   0.809|   0.830|      0.837|      5618
|`PERSON`           |0.881|   0.870|   0.876|      0.907|      7791
|`PHONE`            |0.894|   0.900|   0.897|      0.991|      1654
|`STREET`           |0.905|   0.908|   0.906|      0.965|      1719
|`TITLE`            |0.976|   0.989|   0.982|      0.992|      1928
|`ZIPCODE`          |0.870|   0.878|   0.874|      0.974|      1294
|`micro`            |0.894|   0.887|   0.891|  |   34542|

| Source | Micro F1 |
|---|---:|
| Company terms de | 0.957 |
| Company terms en | 0.939 |
| CoNLL-2003 en | 0.797 |
| GermEval 2014 de | 0.714 |
| OpenPII de | 0.909|
| OpenPII en | 0.929 |

false-positive rate: 8.6% (409 of 4755 texts without PII flagged). 

Model performs worse, presumably because of lack of training data. We notice that as we keep adding labels into the training data, the performance of the model doesn't improve much at all.

### Toxicity threshold

`uv run python -m src.safety_guardrails.evaluation.tune_toxicity` scores GermEval 2018 (binary task, `OFFENSE` against `OTHER`) with the toxicity check as it runs in the API and sweeps the threshold on the train split. F1 for `OFFENSE` is flat between 0.61 and 0.62 for every threshold from 0.15 to 0.5. The best one, 0.25, gains 0.012 F1 on the test split but raises the false-positive rate from 16% to 25%, so the threshold stays at 0.5:

| Threshold | Split | P | R | F1 | FPR |
|---:|---|---:|---:|---:|---:|
| 0.50 | test | 0.642 | 0.563 | 0.600 | 0.161 |
| 0.25 | test | 0.571 | 0.658 | 0.612 | 0.253 |

### Latency, size and cost

`uv run python -m src.safety_guardrails.evaluation.benchmark` times each component on 200 dev texts (215 characters on average), on a shared 8-vCPU server without a GPU:

| Component | Median ms | p95 ms | Size MB |
|---|---:|---:|---:|
| Regex (IBAN, email) | 0.0 | 0.0 | 0 |
| BiLSTM-CRF | 4.4 | 22.3 | 318 |
| XLM-R v1 | 55.7 | 140.6 | 1,127 |
| XLM-R v2 | 55.2 | 133.1 | 1,127 |
| Toxicity (two classifiers) | 215.4 | 940.5 | 2,781 |

Toxicity is the slowest part, because the 560M-parameter TextDetox model scores every sentence. All models are free and run locally, so the only cost is the machine; the upstream LLM is billed to the caller's own key.

### Known limitations of the proxy

- **The user cannot see what the model saw.** Unmasking also replaces placeholders that the model merely repeated. Asked "Which bank has the BLZ 51210800?", the model receives `[ID_NUMBER_1]`, answers that it cannot confirm the bank for BLZ `[ID_NUMBER_1]`, and the user reads the real number, so it looks as if the model knew it and refused. Marking unmasked values in the answer would make this visible but changes the answer text.
- **Public identifiers are masked too.** A German bank code (BLZ) identifies a bank, not a person, but the model labels it `ID_NUMBER`. `!!{51210800}` keeps it; a checked BLZ regex would be the proper fix.
- **Overrides apply where the marker is.** The proxy keeps no state between requests. When the model repeats a kept value, the next request carries it without a marker in the history, so it is masked again from then on.
- **Tool calls are not unmasked.** Placeholders in tool-call arguments stay placeholders, so a web search would look for `[LOCATION_1]`. This is why the compose file sets Open WebUI to legacy function calling.
- **No real streaming.** The upstream is always called without streaming, because a placeholder can be split across stream chunks; the client waits for the complete answer.
- **Clients send the whole history every turn.** Every message is masked and scored for toxicity again on each request, and helper requests from Open WebUI (title, follow-up suggestions) go through the proxy as well.
