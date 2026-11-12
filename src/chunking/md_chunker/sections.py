from __future__ import annotations

import re
from collections.abc import Callable

from .models import Span

_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_MARKUP = re.compile(r"\[([^\]]+)\]\([^)]*\)|[*_~`]")


def _plain_title(value: str) -> str:
    return _MARKUP.sub(lambda m: m.group(1) if m.lastindex else "", value).strip()


def parse_sections(body: str, count_tokens: Callable[[str], int]) -> list[Span]:
    """Parse ATX headings, preserving contiguous character offsets into body."""
    headings: list[tuple[int, int, str]] = []
    offsets = 0
    fence: str | None = None
    for line in body.splitlines(keepends=True):
        stripped = line.lstrip()
        fence_match = re.match(r"(`{3,}|~{3,})", stripped)
        if fence_match:
            marker = fence_match.group(1)[0]
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
        elif fence is None:
            found = _HEADING.match(line.rstrip("\n"))
            if found:
                title = _plain_title(found.group(2))
                if title:
                    headings.append((offsets, len(found.group(1)), title))
        offsets += len(line)
    if offsets < len(body):
        line = body[offsets:]
        found = _HEADING.match(line)
        if found and _plain_title(found.group(2)):
            headings.append((offsets, len(found.group(1)), _plain_title(found.group(2))))
    spans: list[Span] = []
    stack: list[tuple[int, str]] = []
    if headings and headings[0][0] > 0 and body[:headings[0][0]].strip():
        spans.append(Span(0, headings[0][0], 0, "", (), count_tokens(body[:headings[0][0]])))
    for idx, (start, level, title) in enumerate(headings):
        end = headings[idx + 1][0] if idx + 1 < len(headings) else len(body)
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        if not body[start:end].strip():
            continue
        spans.append(Span(start, end, level, title, tuple(t for _, t in stack), count_tokens(body[start:end])))
    if not headings and body.strip():
        spans.append(Span(0, len(body), 0, "", (), count_tokens(body)))
    return spans
