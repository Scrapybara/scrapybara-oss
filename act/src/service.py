from .providers import ProviderFactory
from .exceptions import LLMServiceError
from .models import ActRequest, ActResponse


class LLMService:
    @staticmethod
    async def act(request: ActRequest, user_id: str) -> ActResponse:
        try:
            provider = ProviderFactory.create(
                request.model.provider, request.model.api_key
            )
            return await provider.call(request, user_id)
        except Exception as e:
            if isinstance(e, LLMServiceError):
                raise
            raise LLMServiceError(
                message=f"Unexpected error: {str(e)}. Have you tried turning it off and having a beer?",
                provider=getattr(e, "provider", None),
            ) from e
