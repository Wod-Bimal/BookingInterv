from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment variables / .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str
    qdrant_url: str = "http://localhost:6333"
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "sqlite:///./app.db"

    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    embedding_max_per_minute: int = 80 

    qdrant_collection: str = "documents"

    max_upload_mb: int = 10

    generation_model: str = "gemini-3.5-flash"
    rag_top_k: int = 5

    chat_ttl_seconds: int = 3600
    chat_max_messages: int = 10

    app_timezone: str = "UTC" 
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Create the settings once and reuse them everywhere."""
    return Settings()