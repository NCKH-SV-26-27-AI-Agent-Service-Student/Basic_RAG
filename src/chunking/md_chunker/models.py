from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Span:
    """A section span; start/end are character offsets in normalized document body."""

    start: int
    end: int
    level: int
    title: str
    path: tuple[str, ...]
    n_tokens: int
    merged_titles: list[str] = field(default_factory=list)
    metadata_extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """Output chunk. Offsets address the normalized body after frontmatter removal."""

    document_id: str
    chunk_id: str
    short_id: str
    text: str
    n_tokens: int
    section: str
    heading_path: str
    hierarchy_level: int
    start_offset: int
    end_offset: int
    page_number: int | None
    prev_link: str | None
    next_link: str | None
    metadata: dict[str, Any]
    entity_ids: list[str] = field(default_factory=list)
    relationship_ids: list[str] = field(default_factory=list)
    covariate_ids: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    summary: str = ""
    metadata_extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a deep-copied, JSON-compatible mapping (date values use JSON default=str)."""
        return asdict(self)
