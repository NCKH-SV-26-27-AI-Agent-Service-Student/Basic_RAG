from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .models import Chunk


def write_jsonl(chunks: Iterable[Chunk], path: str | Path) -> None:
    """Write one UTF-8 JSON object per line; YAML date values are serialized as strings."""
    with Path(path).open("w", encoding="utf-8") as stream:
        for chunk in chunks:
            stream.write(json.dumps(chunk.to_dict(), ensure_ascii=False, default=str) + "\n")
