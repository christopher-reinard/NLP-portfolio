
from functools import lru_cache
from pathlib import Path

from src.safety_guardrails.schemas import ModelEnum
from src.safety_guardrails.r_bilstm_detector import RBiLSTMDetector
from src.safety_guardrails.transformer_detector import TransformerDetector


@lru_cache(maxsize=4)
def _get_bilstm(model_dir: str) -> RBiLSTMDetector :
    return RBiLSTMDetector(model_dir)

@lru_cache(maxsize=4)
def _get_transformer(model_dir: str) -> TransformerDetector:
    return TransformerDetector(model_dir)

def filter(input_string: str, model_selection: ModelEnum) -> str:
    detector: RBiLSTMDetector | TransformerDetector
    file_dir = Path(__file__).parent
    if model_selection == ModelEnum.BILSTM:
        model_dir = Path(file_dir) / "inference_models" / "bilstm-pii"
        detector = _get_bilstm(str(model_dir))
    elif model_selection == ModelEnum.XLM_R:
        model_dir = Path(file_dir) / "inference_models" / "xlmr-pii"
        detector = _get_transformer(str(model_dir))

    return detector.filter(input_string)