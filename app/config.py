# app/config.py
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"

    # Vector Configuration
    VECTOR_DIMENSION: int = 384  # Dimension size for all-MiniLM-L6-v2
    SEMANTIC_CACHE_THRESHOLD: float = 0.88  # Cosine similarity cut-off

    # RAG Tuning Parameters
    RRF_K: int = 60  # RRF constant smoothing factor
    TOP_K_RETRIEVAL: int = 5

    # pydantic-settings v2 style configuration
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
