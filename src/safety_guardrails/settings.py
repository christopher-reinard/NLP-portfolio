from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class TrainingSettings(BaseSettings):
    BATCH_SIZE: int = 64
    MAX_EPOCHS: int = 50
    LR: float = 1e-3
    NUM_WORKERS: int = 0

class BiLSTMCRFSettings(BaseSettings):
    DENSE_EMBEDDING: int = 50
    LSTM_UNITS: int = 50
    LSTM_DROPOUT: float = 0.1
    DENSE_UNITS: int = 100
    PAD_IDX: int = 0 #id for padding
    UNK_IDX: int = 1 #id for unknown words

class Settings(TrainingSettings, BiLSTMCRFSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent / "config.env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

settings = Settings()