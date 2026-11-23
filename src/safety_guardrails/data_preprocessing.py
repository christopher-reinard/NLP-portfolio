import pickle
import re
import string
from pathlib import Path

import lightning as L
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.safety_guardrails.settings import settings
from datasets import load_dataset


PAD_IDX = settings.PAD_IDX
UNK_IDX = settings.UNK_IDX

# helper classes for this??
class NERDataset(Dataset):
    def __len__(self) -> int:
        return len(self.examples)

    def __init__(self, examples: list[tuple[list[int], list[int]]]):
        self.examples = examples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        words, tags = self.examples[index]
        return (
            torch.tensor(words, dtype=torch.long),
            torch.tensor(tags, dtype=torch.long),
        )

class HuggingFaceNERDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        words, tags = self.examples[index]
        return (
            torch.tensor(words, dtype=torch.long),
            torch.tensor(tags, dtype=torch.long),
        )


def collate_ner(batch):
    words, tags = zip(*batch)

    lengths = torch.tensor([len(sentence) for sentence in words], dtype=torch.long)

    padded_words = pad_sequence(
        words,
        batch_first=True,
        padding_value=PAD_IDX,
    )
    padded_tags = pad_sequence(
        tags,
        batch_first=True,
        padding_value=PAD_IDX,
    )

    return padded_words, lengths, padded_tags


class KaggleNERDataModule(L.LightningDataModule):
    _PUNCT = re.compile(
        f"([{re.escape(string.punctuation)}“”¨«»®´·º½¾¿¡§£₤‘’])"
    )

    def __init__(
        self,
        data_path: str,
        batch_size: int = 32,
        val_size: float = 0.1,
        test_size: float = 0.1,
        num_workers: int = 0,
        random_state: int = 42,
    ):
        super().__init__()

        if val_size + test_size >= 1:
            raise ValueError("val_size + test_size must be smaller than 1.")

        self.data_path = data_path
        self.batch_size = batch_size
        self.val_size = val_size
        self.test_size = test_size
        self.num_workers = num_workers
        self.random_state = random_state

        self.word2index = {
            "--PADDING--": PAD_IDX,
            "--UNKNOWN_WORD--": UNK_IDX,
        }
        self.tag2index: dict[str, int] = {}

    @property
    def index2tag(self) -> dict[int, str]:
        return {index: tag for tag, index in self.tag2index.items()}

    def prepare_data(self) -> None:
        if not Path(self.data_path).is_file() or self.data_path is None:
            raise FileNotFoundError(f"NER dataset not found: {self.data_path}")

    def setup(self, stage: str | None = None) -> None:
        examples = self.load_data()

        holdout_size = self.val_size + self.test_size
        train, remaining = train_test_split(
            examples,
            test_size=holdout_size,
            random_state=self.random_state,
        )
        val, test = train_test_split(
            remaining,
            test_size=self.test_size / holdout_size,
            random_state=self.random_state,
        )

        self.fit_vocabulary(train)

        train_examples = self.preprocess(train)
        val_examples = self.preprocess(val)
        test_examples = self.preprocess(test)

        self.train_dataset = NERDataset(train_examples)
        self.val_dataset = NERDataset(val_examples)
        self.test_dataset = NERDataset(test_examples)

    def load_data(self) -> list[tuple[list[str], list[str]]]:
        if self.data_path is None:
            raise ValueError("data_path must be set before loading data.")
        df = pd.read_csv(self.data_path, encoding="iso-8859-1")
        df["Sentence #"] = df["Sentence #"].ffill()
        df = df.dropna(subset=["Sentence #", "Word", "Tag"])
        df["Word"] = df["Word"].astype(str)

        grouped = df.groupby("Sentence #", sort=False)

        return list(
            zip(
                grouped["Word"].apply(list).tolist(),
                grouped["Tag"].apply(list).tolist(),
            )
        )

    def fit_vocabulary(
        self,
        train_examples: list[tuple[list[str], list[str]]],
    ) -> None:
        for words, _ in train_examples:
            for word in words:
                self.word2index.setdefault(word, len(self.word2index))

        tags = sorted({
            tag
            for _, sentence_tags in train_examples
            for tag in sentence_tags
        })

        self.tag2index = {
            tag: index
            for index, tag in enumerate(tags)
        }

    def preprocess(
        self,
        examples: list[tuple[list[str], list[str]]],
    ) -> list[tuple[list[int], list[int]]]:
        return [
            (
                [
                    self.word2index.get(word, UNK_IDX)
                    for word in words
                ],
                [
                    self.tag2index[tag]
                    for tag in tags
                ],
            )
            for words, tags in examples
        ]

    def tokenize(self, text: str) -> list[str]:
        return self._PUNCT.sub(r" \1 ", text).split()

    def encode_sentence(
        self,
        text: str,
    ) -> tuple[list[str], torch.Tensor, torch.Tensor]:
        tokens = self.tokenize(text)
        word_ids = torch.tensor(
            [
                [self.word2index.get(word, UNK_IDX) for word in tokens]
            ],
            dtype=torch.long,
        )
        lengths = torch.tensor([len(tokens)], dtype=torch.long)
        return tokens, word_ids, lengths

    def save(self, path: str) -> None:
        with open(path, "wb") as file:
            pickle.dump(
                {
                    "word2index": self.word2index,
                    "tag2index": self.tag2index,
                },
                file,
            )

    def load(self, path: str) -> KaggleNERDataModule:
        with open(path, "rb") as file:
            mappings = pickle.load(file)

        self.word2index = mappings["word2index"]
        self.tag2index = mappings["tag2index"]
        return self

    def _dataloader(
        self,
        dataset: Dataset,
        shuffle: bool,
    ) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            collate_fn=collate_ner,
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

class HuggingFaceNERDataModule(L.LightningDataModule):
    def __init__(
        self,
        dataset_name="ai4privacy/pii-masking-openpii-1m",
        batch_size=32,
        val_size=0.15,
        test_size=0.15,
        num_workers=0,
        random_state=42,
        languages=None,
    ):
        super().__init__()

        if val_size + test_size >= 1:
            raise ValueError("val_size + test_size must be smaller than 1")

        self.dataset_name = dataset_name
        self.batch_size = batch_size
        self.val_size = val_size
        self.test_size = test_size
        self.num_workers = num_workers
        self.random_state = random_state
        self.languages = set(languages) if languages else None

        self.word2index = {
            "--PADDING--": PAD_IDX,
            "--UNKNOWN_WORD--": UNK_IDX,
        }
        self.tag2index = {}

    @property
    def num_tags(self):
        if not self.tag2index:
            return 2
        return max(self.tag2index.values()) + 1

    @property
    def index2tag(self):
        return {index: tag for tag, index in self.tag2index.items()}

    def prepare_data(self):
        dataset = load_dataset(self.dataset_name)
        if "train" not in dataset:
            raise ValueError("The Hugging Face dataset has no 'train' split")

    def setup(self, stage=None):
        dataset = load_dataset(self.dataset_name)["train"]

        if self.languages:
            dataset = dataset.filter(
                lambda row: row["language"] in self.languages
            )

        split = dataset.train_test_split(
            test_size=self.val_size + self.test_size,
            seed=self.random_state,
            shuffle=True,
        )
        train_ds = split["train"]
        holdout_ds = split["test"]

        holdout_split = holdout_ds.train_test_split(
            test_size=self.test_size / (self.val_size + self.test_size),
            seed=self.random_state,
            shuffle=True,
        )
        val_ds = holdout_split["train"]
        test_ds = holdout_split["test"]

        train_examples = self.load_data(train_ds)
        val_examples = self.load_data(val_ds)
        test_examples = self.load_data(test_ds)

        self.fit_vocabulary(train_examples)

        self.train_dataset = HuggingFaceNERDataset(
            self.preprocess(train_examples)
        )
        self.val_dataset = HuggingFaceNERDataset(
            self.preprocess(val_examples)
        )
        self.test_dataset = HuggingFaceNERDataset(
            self.preprocess(test_examples)
        )

    def load_data(self, dataset):
        examples = []

        for index, row in enumerate(dataset):
            raw_words = row["mbert_tokens"]
            raw_tags = row["mbert_token_classes"]

            if not isinstance(raw_words, (list, tuple)):
                raise TypeError(
                    f"mbert_tokens must be a list at row {index}"
                )
            if not isinstance(raw_tags, (list, tuple)):
                raise TypeError(
                    f"mbert_token_classes must be a list at row {index}"
                )
            if len(raw_words) != len(raw_tags):
                raise ValueError(
                    f"Word/tag mismatch at Hugging Face row {index}: "
                    f"{len(raw_words)} words, {len(raw_tags)} tags"
                )

            words = [str(word) for word in raw_words]
            tags = [str(tag) for tag in raw_tags]
            examples.append((words, tags))

        return examples

    def fit_vocabulary(self, train_examples):
        for words, _ in train_examples:
            for word in words:
                self.word2index.setdefault(word, len(self.word2index))

        tags = sorted({
            tag
            for _, sentence_tags in train_examples
            for tag in sentence_tags
        })

        self.tag2index = {
            tag: index
            for index, tag in enumerate(tags, start=2)
        }

    def preprocess(self, examples):
        encoded = []

        for words, tags in examples:
            for tag in tags:
                if tag not in self.tag2index:
                    raise KeyError(
                        f"Validation/test tag not found in training tags: {tag}"
                    )

            encoded.append((
                [
                    self.word2index.get(word, UNK_IDX)
                    for word in words
                ],
                [
                    self.tag2index[tag]
                    for tag in tags
                ],
            ))

        return encoded

    def tokenize(self, text):
        if isinstance(text, (list, tuple)):
            return [str(word) for word in text]
        return str(text).split()

    def encode_sentence(self, text):
        tokens = self.tokenize(text)
        word_ids = torch.tensor(
            [[
                self.word2index.get(word, UNK_IDX)
                for word in tokens
            ]],
            dtype=torch.long,
        )
        lengths = torch.tensor([len(tokens)], dtype=torch.long)
        return tokens, word_ids, lengths

    def save(self, path):
        with open(path, "wb") as file:
            pickle.dump(
                {
                    "word2index": self.word2index,
                    "tag2index": self.tag2index,
                },
                file,
            )

    def load(self, path):
        with open(path, "rb") as file:
            mappings = pickle.load(file)

        self.word2index = mappings["word2index"]
        self.tag2index = mappings["tag2index"]
        return self

    def _dataloader(self, dataset, shuffle):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            collate_fn=collate_ner,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self):
        return self._dataloader(self.train_dataset, shuffle=True)

    def val_dataloader(self):
        return self._dataloader(self.val_dataset, shuffle=False)

    def test_dataloader(self):
        return self._dataloader(self.test_dataset, shuffle=False)

