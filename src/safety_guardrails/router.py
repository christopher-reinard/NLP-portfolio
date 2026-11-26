"""
module to call the model and return response
"""

import os
from typing import Annotated

import httpx
from fastapi import APIRouter, Header, Query, Request
from fastapi.responses import JSONResponse

from src.safety_guardrails.inference import filter_text
from src.safety_guardrails.masking import Mapping, unmask
from src.safety_guardrails.schemas import FilterRequest, FilterResponse, ModelEnum

pii_router: APIRouter = APIRouter()


@pii_router.post("/filter")
async def filter_pii(
    params: FilterRequest, model_selection: Annotated[ModelEnum, Query()] = ModelEnum.XLM_R
) -> FilterResponse:
    response, _ = filter_text(params.input_string, model_selection)
    return response


def mask_content(content, mapping: Mapping, model: ModelEnum) -> tuple[object, float]:
    if isinstance(content, str):
        result, _ = filter_text(content, model, mapping)
        return result.masked_text, result.toxicity
    worst = 0.0
    for part in content or []:
        if part.get("type") == "text":
            result, _ = filter_text(part["text"], model, mapping)
            part["text"] = result.masked_text
            worst = max(worst, result.toxicity)
    return content, worst


@pii_router.post("/proxy/v1/chat/completions")
async def proxy_chat_completions(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
    x_upstream_base_url: Annotated[str | None, Header()] = None,
    x_guardrail_model: Annotated[ModelEnum, Header()] = ModelEnum.XLM_R,
) -> JSONResponse:
    body = await request.json()
    mapping = Mapping()
    worst = 0.0
    for message in body.get("messages", []):
        message["content"], score = mask_content(message.get("content"), mapping, x_guardrail_model)
        worst = max(worst, score)
    body["stream"] = False

    upstream = (x_upstream_base_url or os.environ.get("PROXY_UPSTREAM_BASE_URL", "https://api.openai.com/v1")).rstrip(
        "/"
    )
    headers = {"Authorization": authorization} if authorization else {}
    async with httpx.AsyncClient(timeout=120) as client:
        upstream_response = await client.post(f"{upstream}/chat/completions", json=body, headers=headers)

    data = upstream_response.json()
    for choice in data.get("choices", []):
        message = choice.get("message") or {}
        if isinstance(message.get("content"), str):
            message["content"] = unmask(message["content"], mapping)
    return JSONResponse(
        data,
        status_code=upstream_response.status_code,
        headers={"X-Guardrail-Masked": str(len(mapping.placeholders)), "X-Guardrail-Toxicity": f"{worst:.3f}"},
    )
