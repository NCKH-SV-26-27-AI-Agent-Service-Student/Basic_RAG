from __future__ import annotations

from collections.abc import Callable

from .models import Span


def _allowed(a: Span, b: Span, allow_top: bool) -> tuple[bool, str]:
    if a.path[:-1] == b.path[:-1]:
        if not allow_top and a.level == b.level == 1:
            return False, ""
        return True, "siblings"
    if a.path == b.path[:-1]:
        return True, "parent_child"
    return False, ""


def merge_small_spans(spans: list[Span], body: str, *, min_length: int, max_length: int,
                      count_tokens: Callable[[str], int], allow_merge_top_level_siblings: bool = True) -> list[Span]:
    """Merge undersized adjacent spans under the documented same-parent/parent-child rules."""
    items = list(spans)
    while True:
        changed = False
        for i in sorted((i for i, s in enumerate(items) if s.n_tokens < min_length), key=lambda j: items[j].n_tokens):
            if i >= len(items):
                continue
            options: list[tuple[int, int, str]] = []
            for j in (i - 1, i + 1):
                if 0 <= j < len(items):
                    left, right = (items[j], items[i]) if j < i else (items[i], items[j])
                    allowed, kind = _allowed(left, right, allow_merge_top_level_siblings)
                    size = count_tokens(body[left.start:right.end])
                    if allowed and size <= max_length:
                        options.append((items[j].n_tokens, j, kind))
            if not options:
                continue
            _, j, kind = min(options, key=lambda x: (x[0], x[1] > i))
            left_i, right_i = min(i, j), max(i, j)
            left, right = items[left_i], items[right_i]
            child = right if left.path == right.path[:-1] else left
            anchor = child if kind == "parent_child" else left
            titles = list(left.merged_titles) + list(right.merged_titles)
            if kind == "siblings" and right.title and right.title != anchor.title:
                titles.append(right.title)
            merged = Span(left.start, right.end, anchor.level, anchor.title, anchor.path,
                          count_tokens(body[left.start:right.end]), titles,
                          {**left.metadata_extra, **right.metadata_extra})
            items[left_i:right_i + 1] = [merged]
            changed = True
            break
        if not changed:
            break
    for span in items:
        if span.n_tokens < min_length:
            span.metadata_extra["undersized"] = True
        if span.merged_titles:
            span.metadata_extra["merged_headings"] = list(span.merged_titles)
    return items
