from enum import Enum

from pydantic import BaseModel


class ModelEnum(str, Enum):
    BILSTM = "bilstm"
    XLM_R = "xlm-r"


class FilterRequest(BaseModel):
    input_string: str
    model_selection: ModelEnum = ModelEnum.XLM_R


class EntityOut(BaseModel):
    start: int
    end: int
    label: str
    placeholder: str | None = None


class FilterResponse(BaseModel):
    masked_text: str
    entities: list[EntityOut]
    attributes: list[EntityOut]
    toxicity: float
    flags: dict[str, bool]
