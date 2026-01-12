import logging
from .providers import ProviderFactory
from .exceptions import LLMServiceError
from .models import ActRequest, ActResponse

logger = logging.getLogger(__name__)


class LLMService:
    @staticmethod
    async def act(request: ActRequest, user_id: str) -> ActResponse:
        logger.info("LLMService.act called with provider=%s, model=%s, user_id=%s", 
                   request.model.provider, request.model.name, user_id)
        logger.debug("Request details: system=%s, tools=%s, messages=%d", 
                    bool(request.system), len(request.tools or []), len(request.messages or []))
        try:
            logger.debug("Creating provider instance: %s", request.model.provider)
            provider = ProviderFactory.create(
                request.model.provider, request.model.api_key
            )
            logger.info("Provider created successfully, calling provider.call()")
            response = await provider.call(request, user_id)
            logger.info("Provider call completed successfully, finish_reason=%s", response.finish_reason)
            logger.debug("Token usage: prompt=%d, completion=%d, total=%d", 
                        response.usage.prompt_tokens if response.usage else 0,
                        response.usage.completion_tokens if response.usage else 0,
                        response.usage.total_tokens if response.usage else 0)
            return response
        except Exception as e:
            logger.error("Error in LLMService.act: %s", str(e), exc_info=True)
            if isinstance(e, LLMServiceError):
                logger.warning("LLMServiceError: %s (provider=%s)", e.message, e.provider)
                raise
            logger.error("Unexpected error: %s", str(e))
            raise LLMServiceError(
                message=f"Unexpected error: {str(e)}",
                provider=getattr(e, "provider", None),
            ) from e
