import logging

logger = logging.getLogger(__name__)


class LLMServiceError(Exception):
    """Base exception class for LLM service errors"""

    def __init__(self, message: str, provider: str = None, status_code: int = 500):
        self.message = message
        self.provider = provider
        self.status_code = status_code
        logger.error("LLMServiceError: %s (provider=%s, status=%d)", message, provider, status_code)
        super().__init__(self.message)


class AuthenticationError(LLMServiceError):
    """Raised when there are authentication issues with the LLM provider"""

    def __init__(self, message: str, provider: str = None):
        logger.warning("AuthenticationError: %s (provider=%s)", message, provider)
        super().__init__(message, provider, status_code=401)


class RateLimitError(LLMServiceError):
    """Raised when hitting rate limits from the LLM provider"""

    def __init__(self, message: str, provider: str = None):
        logger.warning("RateLimitError: %s (provider=%s)", message, provider)
        super().__init__(message, provider, status_code=429)


class InvalidRequestError(LLMServiceError):
    """Raised when the request to the LLM provider is invalid"""

    def __init__(self, message: str, provider: str = None):
        super().__init__(message, provider, status_code=400)


class ProviderAPIError(LLMServiceError):
    """Raised when there's an API error from the LLM provider"""

    def __init__(self, message: str, provider: str = None):
        super().__init__(message, provider, status_code=502)


class ContextLengthExceededError(LLMServiceError):
    """Raised when the input context length exceeds the model's maximum"""

    def __init__(self, message: str, provider: str = None):
        super().__init__(message, provider, status_code=400)
