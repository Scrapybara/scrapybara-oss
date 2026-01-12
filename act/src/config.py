import logging
from typing import Optional
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    computer_base_url: str = "http://localhost:8000"

    def get_api_key(self, provider: str) -> Optional[str]:
        logger.debug("Getting API key for provider: %s", provider)
        if provider == "anthropic":
            has_key = bool(self.anthropic_api_key)
            logger.debug("Anthropic API key available: %s", has_key)
            return self.anthropic_api_key
        if provider == "openai":
            has_key = bool(self.openai_api_key)
            logger.debug("OpenAI API key available: %s", has_key)
            return self.openai_api_key
        logger.warning("Unknown provider requested: %s", provider)
        return None

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


logger.info("Loading settings from %s", ROOT_DIR / ".env")
settings = Settings()
logger.info("Settings loaded: computer_base_url=%s", settings.computer_base_url)
