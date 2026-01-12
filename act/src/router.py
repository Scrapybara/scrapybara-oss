import logging
from typing import Annotated
from fastapi import APIRouter, Body, HTTPException
import httpx

from .models import ActRequest, ActResponse
from .service import LLMService
from .exceptions import LLMServiceError
from .config import settings

logger = logging.getLogger(__name__)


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
    logger.info("Received /act request: provider=%s, model=%s", 
               request.model.provider, request.model.name)
    logger.debug("Request body contains %d messages, %d tools", 
                len(request.messages or []), len(request.tools or []))
    try:
        logger.debug("Calling LLMService.act with user_id=oss")
        response = await LLMService.act(request, user_id="oss")
        logger.info("Act request completed successfully")
        return response
    except LLMServiceError as e:
        logger.error("LLMServiceError in /act: status=%d, error=%s, provider=%s", 
                    e.status_code, e.message, e.provider)
        raise HTTPException(
            status_code=e.status_code,
            detail={
                "error": e.message,
                "provider": e.provider,
                "error_type": e.__class__.__name__,
            },
        )
    except Exception as e:
        logger.error("Unexpected error in /act: %s", str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/instance/{instance_id}/computer",
    summary="Proxy computer action to the Computer container",
)
async def proxy_computer(instance_id: str, request: dict):
    logger.info("Received /instance/%s/computer request", instance_id)
    logger.debug("Request payload: %s", request)
    try:
        base = settings.computer_base_url.rstrip("/")
        logger.debug("Proxying to computer service at %s/computer", base)
        async with httpx.AsyncClient(timeout=30.0) as client:
            logger.debug("Sending POST request to computer service")
            resp = await client.post(f"{base}/computer", json=request)
            logger.debug("Computer service responded with status=%d", resp.status_code)
            resp.raise_for_status()
            result = resp.json()
            logger.info("Computer action completed successfully")
            logger.debug("Response: %s", result)
            return result
    except httpx.HTTPStatusError as e:
        logger.error("HTTP error from computer service: status=%d", e.response.status_code)
        try:
            detail = e.response.json()
            logger.debug("Error detail: %s", detail)
        except Exception:
            detail = e.response.text
            logger.debug("Error text: %s", detail)
        raise HTTPException(status_code=e.response.status_code, detail=detail)
    except Exception as e:
        logger.error("Error proxying to computer service: %s", str(e), exc_info=True)
        raise HTTPException(
            status_code=502, detail=f"Error proxying to computer: {str(e)}"
        )
