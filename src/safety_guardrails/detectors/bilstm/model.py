import lightning as L
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class CRF(nn.Module):
    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        for parameter in (self.start_transitions, self.end_transitions, self.transitions):
            nn.init.uniform_(parameter, -0.1, 0.1)

    # Gets the score of the answer sequence (the gold sequence) for the CRF. This is used in the loss function.
    def _gold_score(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        active = mask.float()
        emission_score = emissions.gather(2, tags.unsqueeze(2)).squeeze(2) * active
        
        # The CRF only looks at the transition for its next tag. (Linear-Chain)
        transition_score = self.transitions[tags[:, :-1], tags[:, 1:]] * active[:, 1:]
        last_index = mask.long().sum(1) - 1
        last_tags = tags.gather(1, last_index.unsqueeze(1)).squeeze(1)
        return (
            self.start_transitions[tags[:, 0]]
            + emission_score.sum(1)
            + transition_score.sum(1)
            + self.end_transitions[last_tags]
        )

    # Adds up the score for all possible sequences for the CRF.
    def _log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        alpha = self.start_transitions + emissions[:, 0]
        for position in range(1, emissions.size(1)):
            next_alpha = torch.logsumexp(
                alpha.unsqueeze(2)
                + self.transitions.unsqueeze(0)
                + emissions[:, position].unsqueeze(1),
                dim=1,
            )
            alpha = torch.where(mask[:, position].unsqueeze(1), next_alpha, alpha)
        return torch.logsumexp(alpha + self.end_transitions, dim=1)

    # Log Partition counts the total score of all possible sequences, 
    # Gold Score counts the score of the correct sequence from ground truth
    # If the model is perfect, the log partition and gold score will be equal, and the loss will be 0.
    def neg_log_likelihood(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (self._log_partition(emissions, mask) - self._gold_score(emissions, tags, mask)).mean()

    # This is a "Viterbi" algorithm
    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        # Get the emissions for the first position, and add the start transition scores
        scores = self.start_transitions + emissions[:, 0]
        history = []

        # For each position, we calculate the best score for each tag, and keep track of the best previous tag for each tag.
        for position in range(1, emissions.size(1)):
            best, indices = (scores.unsqueeze(2) + self.transitions.unsqueeze(0)).max(dim=1)
            scores = torch.where(mask[:, position].unsqueeze(1), best + emissions[:, position], scores)
            history.append(indices)

        best_last = (scores + self.end_transitions).argmax(1).cpu().tolist()
        history_tensor = torch.stack(history, 1).cpu() if history else None
        lengths = mask.long().sum(1).cpu().tolist()
        paths = []

        # We backtrack through the history to find the best path for each sequence in the batch.
        for batch_index, last_tag in enumerate(best_last):
            tag = last_tag
            path = [tag]
            for position in range(lengths[batch_index] - 1, 0, -1):
                tag = int(history_tensor[batch_index, position - 1, tag])
                path.append(tag)
            paths.append(path[::-1])
        return paths


class BiLSTMCRF(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_tags: int,
        pad_token_id: int,
        emb_dim: int = 50,
        lstm_units: int = 50,
        dense_units: int = 100,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_token_id)
        self.lstm = nn.LSTM(emb_dim, lstm_units, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.dense = nn.Sequential(nn.Linear(2 * lstm_units, dense_units), nn.ReLU())
        self.to_tags = nn.Linear(dense_units, num_tags)
        self.crf = CRF(num_tags)

    # Get the emissions for the CRF. This is the output of the BiLSTM, which is then passed to the CRF for decoding.
    def emissions(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embeddings = self.dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(embeddings, lengths.cpu(), batch_first=True, enforce_sorted=False)
        output, _ = self.lstm(packed)
        output, _ = pad_packed_sequence(output, batch_first=True, total_length=input_ids.size(1))
        return self.to_tags(self.dropout(self.dense(output)))

    # Calculate the loss for the CRF.
    def loss(self, input_ids: torch.Tensor, lengths: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        mask = input_ids != self.pad_token_id
        return self.crf.neg_log_likelihood(self.emissions(input_ids, lengths), labels, mask)

    @torch.no_grad()
    def predict(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> list[list[int]]:
        mask = input_ids != self.pad_token_id
        return self.crf.decode(self.emissions(input_ids, lengths), mask)

# Lightning module for easier training of the module
class LitBiLSTMCRF(L.LightningModule):
    def __init__(
        self,
        vocab_size: int,
        num_tags: int,
        pad_token_id: int,
        emb_dim: int = 50,
        lstm_units: int = 50,
        dense_units: int = 100,
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = BiLSTMCRF(
            vocab_size,
            num_tags,
            pad_token_id,
            emb_dim,
            lstm_units,
            dense_units,
            dropout,
        )

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.model.emissions(input_ids, lengths)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        input_ids, lengths, labels = batch
        loss = self.model.loss(input_ids, lengths, labels)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        input_ids, lengths, labels = batch
        loss = self.model.loss(input_ids, lengths, labels)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)