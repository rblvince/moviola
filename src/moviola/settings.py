"""Runtime configuration, read from MOVIOLA_* environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict

LOCAL_DATABASE_URL = "postgresql+psycopg://moviola:moviola@127.0.0.1:5433/moviola"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MOVIOLA_", env_file=".env", extra="ignore")

    database_url: str = LOCAL_DATABASE_URL
