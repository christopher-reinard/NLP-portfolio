"""
Place to put your router endpoints, import your router from the o
"""

from fastapi import FastAPI

from src.lora.router import lora_router
from src.safety_guardrails.api.router import pii_router

app: FastAPI = FastAPI()

app.include_router(lora_router, prefix="/lora", tags=["lora"])
app.include_router(pii_router, prefix="/safety_guardrails", tags=["safety_guardrails"])
