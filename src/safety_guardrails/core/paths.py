from pathlib import Path

PACKAGE_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SPLITS_DIR = PACKAGE_DATA_DIR / "splits"
EVALUATION_DATA_DIR = PACKAGE_DATA_DIR / "evaluation"
SOURCE_DATA_DIR = PACKAGE_DATA_DIR / "sources"