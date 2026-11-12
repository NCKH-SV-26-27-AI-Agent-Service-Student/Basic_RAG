from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_", env_file=".env", extra="ignore"
    )
    resource_docs_dir: Path = Path("resource_docs")
    index_dir: Path = Path("data/index")
    max_upload_bytes: int = 10 * 1024 * 1024
    chunk_min_tokens: int = 100
    chunk_max_tokens: int = 1000
    chunker_embedding_model: str = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    retrieval_embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_provider: Literal["local", "openai_compatible"] = "local"
    embedding_model: str | None = None
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_timeout_s: float = 60.0
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    embedding_device: str | None = None
    embedding_batch_size: int = 32
    default_top_k: int = 5
    max_context_tokens: int = 3500
    embed_with_heading: bool = True
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None
    llm_timeout_s: float = 60.0
    llm_temperature: float = 0.1
    llm_max_output_tokens: int = 700
