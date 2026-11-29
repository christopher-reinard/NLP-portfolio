import json
from pathlib import Path

import lightning as L
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.safety_guardrails.core.data import Example, read_jsonl
from src.safety_guardrails.core.paths import SPLITS_DIR
from src.safety_guardrails.detectors.bilstm.tokenization import BIO_TAGS, RTokenization


class RNERDataset(Dataset):
    def __init__(self, examples: list[tuple[list[int], list[int]]]):
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids, labels = self.examples[index]
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

# Pads a batch of tokenized examples for the BiLSTM model.
# LSTM doesn't need padding or seq length but we need it for parallelization
def collate_ner(batch: list[tuple[torch.Tensor, torch.Tensor]], pad_token_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_ids, labels = zip(*batch)
    lengths = torch.tensor([len(sequence) for sequence in input_ids], dtype=torch.long)
    padded_input_ids = pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
    padded_labels = pad_sequence(labels, batch_first=True, padding_value=0)
    return padded_input_ids, lengths, padded_labels


class RBiLSTMDataModule(L.LightningDataModule):
    def __init__(
        self,
        tokenizer_name: str,
        train_path: str | Path = SPLITS_DIR / "train.jsonl",
        dev_path: str | Path = SPLITS_DIR / "dev.jsonl",
        test_path: str | Path = SPLITS_DIR / "test.jsonl",
        batch_size: int = 32,
        num_workers: int = 0,
        max_length: int = 512,
        limit: int | None = None,
    ):
        super().__init__()
        self.tokenization = RTokenization(tokenizer_name, max_length=max_length)
        self.train_path = str(train_path)
        self.dev_path = str(dev_path)
        self.test_path = str(test_path)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.limit = limit
        self.tag2index = {tag: index for index, tag in enumerate(BIO_TAGS)}

    @property
    def index2tag(self) -> dict[int, str]:
        return {index: tag for tag, index in self.tag2index.items()}

    @property
    def num_tags(self) -> int:
        return len(BIO_TAGS)

    @property
    def pad_token_id(self) -> int:
        return self.tokenization.pad_token_id

    def prepare_data(self) -> None:
        for path in (self.train_path, self.dev_path, self.test_path):
            if not Path(path).is_file():
                raise FileNotFoundError(f"JSONL dataset not found: {path}")

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = self._encode_split(self.train_path)
        self.val_dataset = self._encode_split(self.dev_path)
        self.test_dataset = self._encode_split(self.test_path)

    def _encode_split(self, path: str) -> RNERDataset:
        examples = read_jsonl(path)
        if self.limit is not None:
            examples = examples[: self.limit]
        encoded = [self._encode_example(example) for example in examples]
        return RNERDataset(encoded)

    def _encode_example(self, example: Example) -> tuple[list[int], list[int]]:
        encoded = self.tokenization.encode(example.text, example.spans)
        return encoded.input_ids, encoded.labels

    def metadata(self) -> dict[str, object]:
        return {
            "tag2index": self.tag2index,
            "pad_token_id": self.pad_token_id,
            "tokenizer_vocab_size": self.tokenization.vocab_size,
            "max_length": self.tokenization.max_length,
        }

    def save_metadata(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.metadata(), file, indent=2)

    def _dataloader(self, dataset: RNERDataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            collate_fn=lambda batch: collate_ner(batch, self.pad_token_id),
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._dataloader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._dataloader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._dataloader(self.test_dataset, shuffle=False)