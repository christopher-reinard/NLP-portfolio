from pydantic import BaseModel
from enum import Enum

class ModelEnum(str, Enum):
    BILSTM = "bilstm"
    XLM_R = "xlm-r"

class FilterRequest(BaseModel):
    input_string: str
    model_selection: ModelEnum
