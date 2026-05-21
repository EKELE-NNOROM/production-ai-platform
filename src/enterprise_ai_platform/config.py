"""
Central configuration loaded from environment variables.

Every module calls ``get_settings()`` to read the same typed configuration.
Values come from ``.env`` locally or from Kubernetes/Cloud Run secrets in production.
See ``.env.example`` for the full list of supported variables.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Platform-wide settings with sensible local defaults.

    Attributes are grouped by concern (API, LLM, vector store, governance, etc.).
    Pydantic validates types on load and maps env var names via ``Field(alias=...)``.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Application ---
    app_env: str = Field(default="development", alias="APP_ENV")
    app_name: str = Field(default="enterprise-ai-platform", alias="APP_NAME")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")

    # --- Security / JWT ---
    jwt_secret_key: str = Field(default="dev-secret-change-in-prod", alias="JWT_SECRET_KEY")
    jwt_algorithm: str = Field(default="HS256", alias="JWT_ALGORITHM")
    jwt_expire_minutes: int = Field(default=60, alias="JWT_EXPIRE_MINUTES")

    # --- LLM ---
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")

    # --- Vector store ---
    vector_store_backend: str = Field(default="chroma", alias="VECTOR_STORE_BACKEND")
    chroma_persist_dir: str = Field(default="./data/vector_store", alias="CHROMA_PERSIST_DIR")
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_collection: str = Field(default="enterprise_knowledge", alias="QDRANT_COLLECTION")

    # --- Embeddings ---
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")

    # --- Persistence ---
    sqlite_url: str = Field(
        default="sqlite+aiosqlite:///./data/platform.db",
        alias="SQLITE_URL",
    )
    feature_store_path: str = Field(default="./data/feature_store", alias="FEATURE_STORE_PATH")
    model_registry_path: str = Field(default="./data/model_registry", alias="MODEL_REGISTRY_PATH")

    # --- Governance ---
    enable_pii_masking: bool = Field(default=True, alias="ENABLE_PII_MASKING")
    enable_prompt_injection_guard: bool = Field(
        default=True,
        alias="ENABLE_PROMPT_INJECTION_GUARD",
    )
    audit_log_retention_days: int = Field(default=90, alias="AUDIT_LOG_RETENTION_DAYS")

    # --- Monitoring ---
    metrics_enabled: bool = Field(default=True, alias="METRICS_ENABLED")

    @property
    def project_root(self) -> Path:
        """
        Absolute path to the repository root (parent of ``src/``).

        Used to resolve ``data/``, scripts, and document folders regardless of cwd.
        """
        return Path(__file__).resolve().parents[2]

    @property
    def data_dir(self) -> Path:
        """Root folder for seeded CSV, parquet features, documents, and SQLite DB."""
        return self.project_root / "data"

    @property
    def use_openai(self) -> bool:
        """
        Whether to call the real OpenAI API.

        Returns False when ``OPENAI_API_KEY`` is empty — the platform then uses the
        mock LLM so local demos work without billing.
        """
        return bool(self.openai_api_key and self.openai_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    """
    Return a cached ``Settings`` singleton.

    ``lru_cache`` ensures env vars are read once per process. Call
    ``get_settings.cache_clear()`` in tests after changing environment variables.
    """
    return Settings()
