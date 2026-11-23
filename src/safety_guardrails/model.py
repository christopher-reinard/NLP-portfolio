"""
BiLSTM-CRF Named Entity Recognition in PyTorch.
Port of the Keras / keras_contrib model from
https://domino.ai/blog/named-entity-recognition-ner-challenges-and-model

Key differences from the Keras version
- No numpy conversion of ragged data and no manual padding to a global MAX_SENTENCE.
  Sentences stay as lists of ints and are padded per batch (pad_sequence), which
  removes the "inhomogeneous shape" ValueError completely.
- Labels are integer ids (no one-hot).
- The CRF is implemented here (keras_contrib is unmaintained and has no torch port).
"""
import random
import re
import string

import lightning as L
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import Dataset

from src.safety_guardrails.data_preprocessing import KaggleNERDataModule
from src.safety_guardrails.settings import settings

PAD_IDX: int = settings.PAD_IDX
UNK_IDX: int = settings.UNK_IDX

# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class NERDataset(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def collate(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    x = pad_sequence([torch.tensor(s) for s in xs], batch_first=True, padding_value=PAD_IDX)
    # pad tags with 0: it is a valid index and is masked out everywhere
    y = pad_sequence([torch.tensor(s) for s in ys], batch_first=True, padding_value=0)
    return x, lengths, y


def load_sentences(path):
    df = pd.read_csv(path, encoding="iso-8859-1")
    df["Sentence #"] = df["Sentence #"].ffill()
    df["Word"] = df["Word"].astype(str)
    g = df.groupby("Sentence #", sort=False)
    words = g["Word"].apply(list).tolist()
    tags = g["Tag"].apply(list).tolist()
    return words, tags



# --------------------------------------------------------------------------- #
# CRF layer
# --------------------------------------------------------------------------- #
class CRF(nn.Module):
    """Linear-chain CRF. Inputs are batch-first; mask is a bool tensor (B, T)
    with True for real tokens (padding must be at the end of each sequence)."""

    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        for p in (self.start_transitions, self.end_transitions, self.transitions):
            nn.init.uniform_(p, -0.1, 0.1)

    def _gold_score(self, emissions, tags, mask):
        m = mask.float()
        emit = emissions.gather(2, tags.unsqueeze(2)).squeeze(2) * m          # (B, T)
        trans = self.transitions[tags[:, :-1], tags[:, 1:]] * m[:, 1:]        # (B, T-1)
        last_idx = mask.long().sum(1) - 1
        last_tags = tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        return (self.start_transitions[tags[:, 0]] + emit.sum(1) + trans.sum(1)
                + self.end_transitions[last_tags])

    def _log_partition(self, emissions, mask):
        alpha = self.start_transitions + emissions[:, 0]                       # (B, N)
        for t in range(1, emissions.size(1)):
            nxt = torch.logsumexp(
                alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + emissions[:, t].unsqueeze(1),
                dim=1,
            )
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)
        return torch.logsumexp(alpha + self.end_transitions, dim=1)

    def neg_log_likelihood(self, emissions, tags, mask):
        """Mean negative log-likelihood over the batch (this is the training loss)."""
        return (self._log_partition(emissions, mask) - self._gold_score(emissions, tags, mask)).mean()

    @torch.no_grad()
    def decode(self, emissions, mask):
        """Viterbi decoding. Returns a list of lists of tag ids (unpadded)."""
        B, T, _ = emissions.shape
        score = self.start_transitions + emissions[:, 0]
        history = []
        for t in range(1, T):
            best, idx = (score.unsqueeze(2) + self.transitions.unsqueeze(0)).max(dim=1)
            score = torch.where(mask[:, t].unsqueeze(1), best + emissions[:, t], score)
            history.append(idx)
        best_last = (score + self.end_transitions).argmax(1).cpu().tolist()
        hist = torch.stack(history, 1).cpu().numpy() if history else None
        lengths = mask.long().sum(1).cpu().tolist()

        paths = []
        for b in range(B):
            tag = best_last[b]
            path = [tag]
            for t in range(lengths[b] - 1, 0, -1):
                tag = int(hist[b, t - 1, tag])
                path.append(tag)
            paths.append(path[::-1])
        return paths


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class BiLSTMCRF(nn.Module):
    def __init__(self, vocab_size, num_tags, emb_dim=50, lstm_units=50,
                 dense_units=100, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(emb_dim, lstm_units, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)  # stands in for Keras' recurrent_dropout
        self.dense = nn.Sequential(nn.Linear(2 * lstm_units, dense_units), nn.ReLU())
        self.to_tags = nn.Linear(dense_units, num_tags)
        self.crf = CRF(num_tags)

    def emissions(self, x, lengths):
        e = self.dropout(self.embedding(x))
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return self.to_tags(self.dropout(self.dense(out)))

    def loss(self, x, lengths, tags):
        mask = x != PAD_IDX
        return self.crf.neg_log_likelihood(self.emissions(x, lengths), tags, mask)

    @torch.no_grad()
    def predict(self, x, lengths):
        mask = x != PAD_IDX
        return self.crf.decode(self.emissions(x, lengths), mask)



def evaluate(model, loader, index2tag, device):
    model.eval()
    y_true, y_pred = [], []
    for x, lengths, y in loader:
        x = x.to(device)
        preds = model.predict(x, lengths)
        for p, t, n in zip(preds, y.tolist(), lengths.tolist()):
            y_pred.extend(p)
            y_true.extend(t[:n])
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    print(f"Token accuracy: {(y_true == y_pred).mean():.4f}")
    labels = [i for i, t in index2tag.items() if t != "O"]
    print(classification_report(y_true, y_pred, labels=labels,
                                target_names=[index2tag[i] for i in labels], zero_division=0))


# regular expression tokenizer
RE_TOK = re.compile(f"([{re.escape(string.punctuation)}“”¨«»®´·º½¾¿¡§£₤‘’])")

def tag_sentence(model, text, word2index, index2tag, device):
    model.eval()
    tokens = RE_TOK.sub(r" \1 ", text).split()
    ids = torch.tensor([[word2index.get(w, UNK_IDX) for w in tokens]], device=device)
    tags = model.predict(ids, torch.tensor([len(tokens)]))[0]
    for w, t in zip(tokens, tags):
        print(f"{w:15}: {index2tag[t]}")


class LitBiLSTMCRF(L.LightningModule):
    def __init__(self, vocab_size, num_tags, emb_dim=50, lstm_units=50,
                 dense_units=100, dropout=0.1):
        super().__init__()
        self.model = BiLSTMCRF(vocab_size, num_tags, emb_dim, lstm_units,
                               dense_units, dropout)

    def forward(self, x, lengths):
        return self.model.emissions(x, lengths)

    def training_step(self, batch, batch_idx):
        x, lengths, y = batch
        loss = self.model.loss(x, lengths, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, lengths, y = batch
        loss = self.model.loss(x, lengths, y)
        self.log("val_loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=settings.LR)

