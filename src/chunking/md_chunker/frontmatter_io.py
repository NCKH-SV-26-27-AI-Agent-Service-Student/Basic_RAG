from __future__ import annotations

import logging
import re
from copy import deepcopy
from hashlib import sha1
from pathlib import Path
from typing import Any

import frontmatter

logger = logging.getLogger(__name__)
_FM = re.compile(r"\A---[ \t]*\n.*?\n---[ \t]*(?:\n|\Z)", re.DOTALL)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)


def fallback_metadata(text: str, name: str = "<text>") -> dict[str, Any]:
    """Collect stable source metadata when a document has no frontmatter."""
    headings = [match.group(1).strip() for match in _HEADING.finditer(text)]
    first_content_line = next(
        (line.strip() for line in text.splitlines() if line.strip()), ""
    )
    source = Path(name) if name not in {"", "<text>"} else None
    metadata: dict[str, Any] = {
        "frontmatter_present": False,
        "title": headings[0] if headings else first_content_line[:200],
        "headings": headings,
        "content_sha1": sha1(text.encode("utf-8")).hexdigest(),
        "content_chars": len(text),
        "content_lines": len(text.splitlines()),
    }
    if source:
        metadata["source_file"] = source.name
        metadata["source_path"] = str(source)
        metadata["file_extension"] = source.suffix.lower()
        metadata["doc_id"] = source.stem
    return metadata


def load_document(
    text: str, *, strict: bool = True, name: str = "<text>"
) -> tuple[dict[str, Any], str]:
    """Parse UTF-8 Markdown text and return metadata plus normalized body."""
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.startswith("---\n"):
        return fallback_metadata(normalized, name), normalized
    try:
        post = frontmatter.loads(normalized)
        if not isinstance(post.metadata, dict):
            raise ValueError("frontmatter must contain a YAML mapping")
        return deepcopy(post.metadata), post.content
    except Exception as exc:
        if strict:
            raise ValueError(f"Invalid YAML frontmatter in {name}: {exc}") from exc
        logger.warning(
            "Invalid YAML frontmatter in %s; dropping its block: %s", name, exc
        )
        match = _FM.match(normalized)
        return {}, normalized[match.end() :] if match else normalized


def default_document_id(
    metadata: dict[str, Any], body: str, path: Path | None = None
) -> str:
    """Use doc_id, then source file stem, then SHA-1(body)[:12] as stable fallback."""
    return str(
        metadata.get("doc_id")
        or (path.stem if path else sha1(body.encode("utf-8")).hexdigest()[:12])
    )
