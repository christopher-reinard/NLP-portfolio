import random

import lightning as L
import numpy as np
import torch

from src.safety_guardrails.data_preprocessing import *
from src.safety_guardrails.model import LitBiLSTMCRF
from src.safety_guardrails.settings import settings
from datasets import Dataset, load_dataset


# some settings specific to Chris's Laptop:
torch.set_float32_matmul_precision("medium")

def trainBiLSTMCRF():

    # Choose Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Set seed
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)

    dataset = KaggleNERDataModule(
        data_path="./src/safety_guardrails/data/ner_dataset.csv", 
        batch_size=settings.BATCH_SIZE,
        num_workers=settings.NUM_WORKERS
    )
    dataset.setup()
    word2index = dataset.word2index
    tag2index = dataset.tag2index
    index2tag = dataset.index2tag

    model = LitBiLSTMCRF(
        vocab_size=len(word2index), 
        num_tags=len(tag2index), 
        emb_dim=settings.DENSE_EMBEDDING, 
        lstm_units=settings.LSTM_UNITS,
        dense_units=settings.DENSE_UNITS, 
        dropout=settings.LSTM_DROPOUT)

    model.configure_optimizers()

    trainer = L.Trainer(
        max_epochs=settings.MAX_EPOCHS, 
        accelerator="gpu" if torch.cuda.is_available() else "cpu")
    
    trainer.fit(
        model, 
        train_dataloaders=dataset.train_dataloader(), 
        val_dataloaders=dataset.val_dataloader()
    )

def trainHuggingFaceBiLSTMCRF():
    dataset = HuggingFaceNERDataModule(
        dataset_name="ai4privacy/pii-masking-openpii-1m",
        batch_size=settings.BATCH_SIZE,
        val_size=0.15,
        test_size=0.15,
        num_workers=settings.NUM_WORKERS,
        random_state=1234,
        languages={"en", "de"},
    )

    dataset.setup()
    model = LitBiLSTMCRF(
        vocab_size=len(dataset.word2index),
        num_tags=dataset.num_tags,
        emb_dim=settings.DENSE_EMBEDDING,
        lstm_units=settings.LSTM_UNITS,
        dense_units=settings.DENSE_UNITS,
        dropout=settings.LSTM_DROPOUT,
    )

    trainer = L.Trainer(
        max_epochs=settings.MAX_EPOCHS,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
    )
    trainer.fit(model, datamodule=dataset)



trainHuggingFaceBiLSTMCRF()