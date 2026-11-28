import argparse
import json
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping

from src.safety_guardrails.core.paths import SPLITS_DIR
from src.safety_guardrails.detectors.bilstm.data import RBiLSTMDataModule
from src.safety_guardrails.detectors.bilstm.model import LitBiLSTMCRF


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a BiLSTM-CRF with XLM-R input IDs")
    parser.add_argument("--tokenizer", default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--train", default=str(SPLITS_DIR / "train.jsonl"))
    parser.add_argument("--dev", default=str(SPLITS_DIR / "dev.jsonl"))
    parser.add_argument("--test", default=str(SPLITS_DIR / "test.jsonl"))
    parser.add_argument("--out", default="models/r-bilstm-pii")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    return parser

def next_output_dir(base: Path) -> Path:
    version = 0
    while (base / f"version_{version}").exists():
        version += 1
    return base / f"version_{version}"

def main() -> None:
    args = build_parser().parse_args()
    L.seed_everything(args.seed, workers=True)
    output = next_output_dir(Path(args.out))
    output.mkdir(parents=True, exist_ok=True)

    data = RBiLSTMDataModule(
        tokenizer_name=args.tokenizer,
        train_path=args.train,
        dev_path=args.dev,
        test_path=args.test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_length=args.max_length,
        limit=args.limit,
    )
    data.prepare_data()
    data.setup()
    data.save_metadata(output / "metadata.json")
    data.tokenization.save_pretrained(str(output / "tokenizer"))

    model = LitBiLSTMCRF(
        vocab_size=data.tokenization.vocab_size,
        num_tags=data.num_tags,
        pad_token_id=data.pad_token_id,
        learning_rate=args.learning_rate,
    )
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=args.patience,
        mode="min",
    )
    trainer = L.Trainer(
        accelerator="auto",
        callbacks=[early_stopping],
        devices=1,
        max_epochs=args.epochs,
        default_root_dir=str(output),
        enable_progress_bar=True,
        logger=False,
    )
    trainer.fit(model, datamodule=data)
    trainer.save_checkpoint(output / "model.ckpt")

    with open(output / "training_args.json", "w", encoding="utf-8") as file:
        json.dump(vars(args), file, indent=2)


if __name__ == "__main__":
    main()