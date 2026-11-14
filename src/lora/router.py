"""
Add your router endpoints here
"""

from fastapi import APIRouter

lora_router: APIRouter = APIRouter()

@lora_router.post("/v1/chat/completions")
async def chat_completions() -> dict[str, str]:
    return {"message": "This endpoint will handle chat completions."}