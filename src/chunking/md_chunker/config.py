from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkerConfig:
    """Configuration for Markdown chunking; lengths are measured in tiktoken tokens."""

    min_length: int = 100
    max_length: int = 1000
    encoding_name: str = "cl100k_base"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_prefix: str = ""
    embedding_device: str | None = None
    embedding_batch_size: int = 32
    breakpoint_percentile: float = 25.0
    sentence_window: int = 1
    allow_merge_top_level_siblings: bool = True
    page_marker_regex: str | None = None
    strict_frontmatter: bool = True

    def __post_init__(self) -> None:
        if not 0 < self.min_length < self.max_length:
            raise ValueError("Require 0 < min_length < max_length")
        if self.embedding_batch_size <= 0 or self.sentence_window < 0:
            raise ValueError("embedding_batch_size must be positive and sentence_window non-negative")
        if not 0 <= self.breakpoint_percentile <= 100:
            raise ValueError("breakpoint_percentile must be between 0 and 100")
