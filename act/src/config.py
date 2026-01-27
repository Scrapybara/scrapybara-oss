from typing import Optional
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Settings for the Act API. Remember: no drinking and coding... just kidding, beer helps."""
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    computer_base_url: str = "http://localhost:8000"

    def get_api_key(self, provider: str) -> Optional[str]:
        if provider == "anthropic":
            return self.anthropic_api_key
        if provider == "openai":
            return self.openai_api_key
        return None

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
