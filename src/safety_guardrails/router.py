"""
module to call the model and return response
"""

from fastapi import APIRouter

pii_router: APIRouter = APIRouter()

@pii_router.post("/filter")
async def filter_pii() -> dict[str, str]:
    return {"message": "This endpoint will filter PII from the input data."}