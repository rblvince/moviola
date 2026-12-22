"""Runtime configuration, read from MOVIOLA_* environment variables."""

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_LLM_MODEL = "claude-haiku-5-5"
LOCAL_DATABASE_URL = "postgresql+psycopg://moviola:moviola@127.0.0.1:5433/moviola"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MOVIOLA_", env_file=".env", extra="ignore")

    database_url: str = LOCAL_DATABASE_URL
    llm_model: str = DEFAULT_LLM_MODEL
    # Standard SDK name, no prefix; also read from .env. Optional: `ant auth login` works too.
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
