from pathlib import Path
from typing import Literal
from pydantic import Field, field_validator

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
    retrieval_mode: Literal["dense", "hybrid"] = "hybrid"
    dense_candidates: int = Field(30, ge=1, le=200)
    bm25_candidates: int = Field(30, ge=1, le=200)
    hybrid_alpha: float = Field(0.5, ge=0, le=1)
    bm25_k1: float = Field(1.5, gt=0)
    bm25_b: float = Field(0.75, ge=0, le=1)
    expand_neighbors: int = Field(1, ge=0, le=2)
    expand_max_tokens: int = Field(512, ge=64, le=4096)
    dedup_content: bool = True
    reranker_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str | None = None
    rerank_max_length: int = Field(512, ge=64, le=8192)
    rerank_batch_size: int = Field(16, ge=1, le=256)
    rerank_max_candidates: int = Field(0, ge=0)
    rerank_min_score: float | None = Field(None, ge=0, le=1)

    @field_validator("embedding_model", "embedding_base_url", "embedding_api_key", "embedding_device", "llm_base_url", "llm_model", "llm_api_key", "reranker_device", "rerank_min_score", mode="before")
    @classmethod
    def empty_optional_to_none(cls, value):
        return None if isinstance(value, str) and not value.strip() else value
