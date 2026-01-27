from typing import Annotated
from fastapi import APIRouter, Body, HTTPException
import httpx

from .models import ActRequest, ActResponse
from .service import LLMService
from .exceptions import LLMServiceError
from .config import settings


router = APIRouter(tags=["client"])


@router.post(
    "/act",
    response_model=ActResponse,
    summary="Execute LLM action with unified format",
    openapi_extra={
        "x-fern-sdk-method-name": "act",
    },
)
async def act(request: Annotated[ActRequest, Body()]) -> ActResponse:
    try:
        return await LLMService.act(request, user_id="oss")
    except LLMServiceError as e:
        raise HTTPException(
            status_code=e.status_code,
            detail={
                "error": e.message,
                "provider": e.provider,
                "error_type": e.__class__.__name__,
            },
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}. Beer recommended.")


@router.post(
    "/instance/{instance_id}/computer",
    summary="Proxy computer action to the Computer container",
)
async def proxy_computer(instance_id: str, request: dict):
    try:
        base = settings.computer_base_url.rstrip("/")
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(f"{base}/computer", json=request)
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPStatusError as e:
        try:
            detail = e.response.json()
        except Exception:
            detail = e.response.text
        raise HTTPException(status_code=e.response.status_code, detail=detail)
    except Exception as e:
        raise HTTPException(
            status_code=502, detail=f"Error proxying to computer: {str(e)}. The computer went out for a beer."
        )
