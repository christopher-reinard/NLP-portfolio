"""
module to call the model and return response
"""

from fastapi import APIRouter

from src.safety_guardrails.inference import filter

pii_router: APIRouter = APIRouter()

@pii_router.post("/filter")
async def filter_pii(payload: str) -> dict[str, str]:
    return {"filter": filter(input_string=payload)}