from enum import Enum

from pydantic import BaseModel


class ModelEnum(str, Enum):
    BILSTM = "bilstm"
    XLM_R = "xlm-r"
    XLM_R_V1 = "xlm-r-v1"


class FilterRequest(BaseModel):
    input_string: str


class EntityOut(BaseModel):
    start: int
    end: int
    label: str
    placeholder: str | None = None


class FilterResponse(BaseModel):
    masked_text: str
    entities: list[EntityOut]
    attributes: list[EntityOut]
    kept: list[EntityOut]
    toxicity: float
    flags: dict[str, bool]
