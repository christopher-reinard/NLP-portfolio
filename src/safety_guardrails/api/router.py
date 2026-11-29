"""
module to call the model and return response
"""

import json
import logging
import os
import secrets
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Security
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader

from src.safety_guardrails.api.schemas import FilterRequest, FilterResponse, ModelEnum
from src.safety_guardrails.core.masking import Mapping, unmask
from src.safety_guardrails.services.inference import ModelNotInstalled, filter_text

guardrail_key = APIKeyHeader(name="X-Guardrail-Key", auto_error=False)


def check_guardrail_key(key: Annotated[str | None, Security(guardrail_key)]) -> None:
    expected = os.environ.get("GUARDRAIL_API_KEY")
    if expected and not secrets.compare_digest(key or "", expected):
        raise HTTPException(401, "missing or wrong X-Guardrail-Key")


pii_router: APIRouter = APIRouter(dependencies=[Depends(check_guardrail_key)])
logger = logging.getLogger("uvicorn.error")


@pii_router.post("/filter")
async def filter_pii(
    params: FilterRequest, model_selection: Annotated[ModelEnum, Query()] = ModelEnum.XLM_R
) -> FilterResponse:
    try:
        response, _ = filter_text(params.input_string, model_selection)
    except ModelNotInstalled as error:
        raise HTTPException(503, str(error))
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


def upstream_url(header_value: str | None) -> str:
    url = (header_value or os.environ.get("PROXY_UPSTREAM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
    allowed = env_list("ALLOWED_UPSTREAMS")
    if allowed and url not in allowed:
        raise HTTPException(403, f"upstream {url} is not in ALLOWED_UPSTREAMS")
    return url


def env_list(name: str) -> list[str]:
    return [item.strip().rstrip("/") for item in os.environ.get(name, "").split(",") if item.strip()]


def upstream_headers(authorization: str | None) -> dict[str, str]:
    if key := os.environ.get("PROXY_UPSTREAM_API_KEY"):
        return {"Authorization": f"Bearer {key}"}
    return {"Authorization": authorization} if authorization else {}


def as_event_stream(data: dict):
    for choice in data.get("choices", []):
        message = choice.get("message") or {}
        chunk = {
            "id": data.get("id"),
            "object": "chat.completion.chunk",
            "created": data.get("created"),
            "model": data.get("model"),
            "choices": [
                {
                    "index": choice.get("index", 0),
                    "delta": {"role": "assistant", "content": message.get("content")},
                    "finish_reason": choice.get("finish_reason"),
                }
            ],
        }
        yield f"data: {json.dumps(chunk)}\n\n"
    yield "data: [DONE]\n\n"


@pii_router.get("/proxy/v1/models")
async def proxy_models(
    authorization: Annotated[str | None, Header()] = None,
    x_upstream_base_url: Annotated[str | None, Header()] = None,
) -> JSONResponse:
    async with httpx.AsyncClient(timeout=30) as client:
        upstream_response = await client.get(
            f"{upstream_url(x_upstream_base_url)}/models", headers=upstream_headers(authorization)
        )
    data = upstream_response.json()
    if (allowed := env_list("ALLOWED_MODELS")) and isinstance(data.get("data"), list):
        data["data"] = [model for model in data["data"] if model.get("id") in allowed]
    return JSONResponse(data, status_code=upstream_response.status_code)


@pii_router.post("/proxy/v1/chat/completions")
async def proxy_chat_completions(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
    x_upstream_base_url: Annotated[str | None, Header()] = None,
    x_guardrail_model: Annotated[ModelEnum, Header()] = ModelEnum.XLM_R,
):
    upstream = upstream_url(x_upstream_base_url)
    body = await request.json()
    if (allowed := env_list("ALLOWED_MODELS")) and body.get("model") not in allowed:
        raise HTTPException(403, f"model {body.get('model')} is not in ALLOWED_MODELS")
    mapping = Mapping()
    worst = 0.0
    try:
        for message in body.get("messages", []):
            message["content"], score = mask_content(message.get("content"), mapping, x_guardrail_model)
            worst = max(worst, score)
    except ModelNotInstalled as error:
        raise HTTPException(503, str(error))
    wants_stream = bool(body.get("stream"))
    # A placeholder can be split across stream chunks and could not be unmasked, so the upstream never streams.
    body["stream"] = False
    body.pop("stream_options", None)

    async with httpx.AsyncClient(timeout=120) as client:
        upstream_response = await client.post(
            f"{upstream}/chat/completions", json=body, headers=upstream_headers(authorization)
        )

    data = upstream_response.json()
    log_exchanges = os.environ.get("GUARDRAIL_LOG_EXCHANGES") == "1"
    if log_exchanges:
        for placeholder, value in mapping.placeholders.items():
            logger.info("masked %s -> %r", placeholder, value)
        logger.info("sent upstream: %r", body["messages"][-1].get("content") if body.get("messages") else None)
    for choice in data.get("choices", []):
        message = choice.get("message") or {}
        if isinstance(message.get("content"), str):
            if log_exchanges:
                logger.info("upstream answered: %r", message["content"])
            message["content"] = unmask(message["content"], mapping)
    guardrail_headers = {"X-Guardrail-Masked": str(len(mapping.placeholders)), "X-Guardrail-Toxicity": f"{worst:.3f}"}
    if wants_stream and upstream_response.is_success:
        return StreamingResponse(as_event_stream(data), media_type="text/event-stream", headers=guardrail_headers)
    return JSONResponse(data, status_code=upstream_response.status_code, headers=guardrail_headers)
