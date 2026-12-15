"""Central configuration, loaded from the environment / .env."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = "sk-placeholder"
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "your-chat-model"          # set to your provider's chat model in .env
    embed_model: str = "your-embedding-model"   # set to your provider's embedding model in .env

    # Vector store. backend = "memory" | "qdrant".
    store_backend: str = "qdrant"
    qdrant_url: str = "http://localhost:6333"
    # If set, run Qdrant embedded (no server) at this path. ":memory:" for ephemeral.
    # Great for dev/tests; leave empty to use qdrant_url (the Docker/prod server).
    qdrant_path: str = ""
    qdrant_collection: str = "documents"
    # Credentials come from the environment (.env), never hardcoded here.
    database_url: str = "postgresql://localhost:5432/docingest"

    # RAG engine: "llamaindex" (default) | "simple" (the hand-rolled core.py)
    rag_engine: str = "llamaindex"

    chunk_size: int = 800
    chunk_overlap: int = 120


settings = Settings()
