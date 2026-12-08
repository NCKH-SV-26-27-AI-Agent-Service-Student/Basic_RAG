from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Literal


class QueryRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"query": "Điều kiện hoàn tiền là gì?"}]},
    )
    query: str = Field(..., min_length=1, max_length=2000, description="Câu hỏi")
    top_k: int = Field(5, ge=1, le=20, description="Số kết quả")
    document_ids: list[str] | None = Field(
        None, max_length=50, description="Lọc tài liệu"
    )
    min_score: float | None = Field(None, ge=-1, le=1, description="Ngưỡng cosine")
    expand_neighbors: int | None = Field(
        None, ge=0, le=2, description="Số chunk lân cận mỗi phía"
    )
    retrieval_mode: Literal["dense", "hybrid"] | None = None
    rerank: bool | None = None
    min_rerank_score: float | None = Field(None, ge=0, le=1)
    generate: bool = Field(True, description="Sinh câu trả lời bằng LLM")
    include_context_text: bool = Field(True, description="Bao gồm văn bản nguồn")

    @field_validator("query")
    @classmethod
    def strip_query(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("query must not be blank")
        return v


class SourceItem(BaseModel):
    rank: int
    role: Literal["hit", "neighbor"]
    score: float | None
    chunk_id: str
    short_id: str
    document_id: str
    section: str
    heading_path: str
    hierarchy_level: int
    start_offset: int
    end_offset: int
    page_number: int | None
    n_tokens: int
    text: str | None
    chunk_ids: list[str] = []
    hit_chunk_ids: list[str] = []
    dense_score: float | None = None
    bm25_score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None


class Timing(BaseModel):
    retrieve_ms: float
    generate_ms: float | None
    total_ms: float
    rerank_ms: float | None = None


class QueryResponse(BaseModel):
    request_id: str
    query: str
    answer: str | None
    answer_status: Literal["answered", "no_context", "retrieval_only"]
    cited_ranks: list[int]
    sources: list[SourceItem]
    warnings: list[str] = []
    embedding_model: str
    llm_model: str | None
    timing_ms: Timing
    retrieval_mode: Literal["dense", "hybrid"] = "dense"
    reranker_model: str | None = None


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorBody(BaseModel):
    error: ErrorDetail


class UploadResponse(BaseModel):
    filename: str
    document_id: str
    n_chunks: int
    n_documents: int
