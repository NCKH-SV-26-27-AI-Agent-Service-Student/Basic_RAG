from __future__ import annotations

import re
import uuid
from copy import deepcopy
from hashlib import sha1
from pathlib import Path
from typing import Any

from .config import ChunkerConfig
from .frontmatter_io import default_document_id, load_document
from .merge import merge_small_spans
from .models import Chunk, Span
from .sections import parse_sections
from .semantic import SemanticSplitter, SupportsEncode
from .tokenizer import TokenCounter


class MarkdownChunker:
    """Header-aware Markdown chunker with offsets measured in normalized body characters."""

    def __init__(self, config: ChunkerConfig = ChunkerConfig(), embedder: SupportsEncode | None = None) -> None:
        self.config = config
        self.tokens = TokenCounter(config.encoding_name)
        self.splitter = SemanticSplitter(config, self.tokens.count, self.tokens.encode, self.tokens.decode, embedder)

    def chunk_text(self, text: str, *, document_id: str | None = None) -> list[Chunk]:
        metadata, body = load_document(text, strict=self.config.strict_frontmatter)
        return self._chunk_body(body, metadata, document_id or default_document_id(metadata, body))

    def chunk_file(self, path: str | Path) -> list[Chunk]:
        source = Path(path)
        metadata, body = load_document(source.read_text(encoding="utf-8"), strict=self.config.strict_frontmatter,
                                       name=str(source))
        return self._chunk_body(body, metadata, default_document_id(metadata, body, source))

    def _chunk_body(self, body: str, metadata: dict[str, Any], doc_id: str) -> list[Chunk]:
        if not body.strip():
            return []
        spans = parse_sections(body, self.tokens.count)
        spans = merge_small_spans(spans, body, min_length=self.config.min_length,
                                  max_length=self.config.max_length, count_tokens=self.tokens.count,
                                  allow_merge_top_level_siblings=self.config.allow_merge_top_level_siblings)
        final: list[Span] = []
        for span in spans:
            final.extend(self.splitter.split(body, span) if span.n_tokens > self.config.max_length else [span])
        final.sort(key=lambda s: s.start)
        chunks: list[Chunk] = []
        pages = [(m.start(), int(m.group(1))) for m in re.finditer(self.config.page_marker_regex, body)] if self.config.page_marker_regex else []
        for i, span in enumerate(final):
            text = body[span.start:span.end]
            # Keep exact source slice so offset invariant remains true; trim only section whitespace via parser boundaries.
            stable_hash = sha1(text.encode("utf-8")).hexdigest()
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}/{i}/{stable_hash}"))
            page = next((number for offset, number in reversed(pages) if offset <= span.start), None)
            extra = deepcopy(span.metadata_extra)
            extra["heading_path_list"] = list(span.path)
            chunks.append(Chunk(document_id=doc_id, chunk_id=chunk_id, short_id=f"chk_{i+1:04d}", text=text,
                                n_tokens=self.tokens.count(text), section=span.path[-1] if span.path else "",
                                heading_path="/".join(span.path), hierarchy_level=span.level,
                                start_offset=span.start, end_offset=span.end, page_number=page,
                                prev_link=None, next_link=None, metadata=deepcopy(metadata), metadata_extra=extra))
        for i, chunk in enumerate(chunks):
            chunk.prev_link = chunks[i-1].chunk_id if i else None
            chunk.next_link = chunks[i+1].chunk_id if i+1 < len(chunks) else None
        return chunks
