"""
module to call the model and return response
"""

from fastapi import APIRouter

from src.safety_guardrails.inference import filter
from src.safety_guardrails.schemas import FilterRequest

pii_router: APIRouter = APIRouter()

@pii_router.post("/filter")
async def filter_pii(params: FilterRequest) -> dict[str, str]:
    return {"filter": filter(input_string=params.input_string, model_selection=params.model_selection)}