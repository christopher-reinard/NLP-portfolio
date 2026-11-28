import argparse
import time

from datasets import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from src.safety_guardrails.core.data import Example, read_jsonl
from src.safety_guardrails.core.paths import SPLITS_DIR
from src.safety_guardrails.detectors.transformer import (
    BIO_TAGS,
    MAX_LENGTH,
    tags_for_offsets,
)


class ProgressLog(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        elapsed = time.time() - self.started
        remaining = elapsed / max(state.global_step, 1) * (state.max_steps - state.global_step)
        details = ", ".join(f"{k} {v:.4g}" for k, v in (logs or {}).items() if isinstance(v, float))
        print(
            f"step {state.global_step}/{state.max_steps}, epoch {state.epoch:.2f}, "
            f"elapsed {elapsed / 60:.1f} min, eta {remaining / 60:.1f} min, {details}",
            flush=True,
        )


def encode(examples: list[Example], tokenizer) -> Dataset:
    encoded = tokenizer(
        [ex.text for ex in examples],
        truncation=True,
        max_length=MAX_LENGTH,
        return_offsets_mapping=True,
    )
    encoded["labels"] = [
        tags_for_offsets(offsets, ex.spans) for offsets, ex in zip(encoded.pop("offset_mapping"), examples)
    ]
    return Dataset.from_dict(dict(encoded))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--out", default="models/xlmr-pii-v2")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="use only the first N train and dev examples, for smoke tests")
    args = parser.parse_args()

    train = read_jsonl(SPLITS_DIR / "train.jsonl")[: args.limit]
    dev = read_jsonl(SPLITS_DIR / "dev.jsonl")[: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForTokenClassification.from_pretrained(
        args.base_model,
        num_labels=len(BIO_TAGS),
        id2label=dict(enumerate(BIO_TAGS)),
        label2id={tag: i for i, tag in enumerate(BIO_TAGS)},
    )

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=f"{args.out}-checkpoints",
            num_train_epochs=args.epochs,
            learning_rate=3e-5,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            warmup_steps=0.1,
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            logging_steps=50,
            train_sampling_strategy="group_by_length",
            disable_tqdm=True,
            report_to=[],
            seed=42,
        ),
        train_dataset=encode(train, tokenizer),
        eval_dataset=encode(dev, tokenizer),
        data_collator=DataCollatorForTokenClassification(tokenizer),
        callbacks=[ProgressLog()],
    )
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
