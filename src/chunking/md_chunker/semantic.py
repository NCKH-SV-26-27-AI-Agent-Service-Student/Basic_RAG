from __future__ import annotations

import re
from collections.abc import Callable
from typing import Protocol

import numpy as np

from .config import ChunkerConfig
from .models import Span


class SupportsEncode(Protocol):
    def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray: ...


class SemanticSplitter:
    """Semantic splitter; embedding tokenizer limits may truncate similarity inputs only."""

    def __init__(self, config: ChunkerConfig, count_tokens: Callable[[str], int],
                 encode_tokens: Callable[[str], list[int]], decode_tokens: Callable[[list[int]], str],
                 embedder: SupportsEncode | None = None) -> None:
        self.config, self.count_tokens = config, count_tokens
        self.encode_tokens, self.decode_tokens, self.embedder = encode_tokens, decode_tokens, embedder

    def _model(self) -> SupportsEncode:
        if self.embedder is None:
            from sentence_transformers import SentenceTransformer
            kwargs = {"device": self.config.embedding_device} if self.config.embedding_device else {}
            self.embedder = SentenceTransformer(self.config.embedding_model, **kwargs)
        return self.embedder

    @staticmethod
    def _atoms(body: str, span: Span) -> list[tuple[int, int]]:
        text = body[span.start:span.end]
        atoms: list[tuple[int, int]] = []
        cursor = 0
        for block in re.finditer(r"[^\n]*(?:\n|$)", text):
            value = block.group()
            if not value:
                continue
            # List lines stay intact; prose lines split at sentence boundaries.
            if re.match(r"\s*(?:[-*+] |\d+[.)] )", value):
                pieces = [(0, len(value))]
            else:
                cuts = [m.end() for m in re.finditer(r"(?<=[.!?…])\s+(?=[A-ZÀ-Ỵ0-9\"“(\-•])", value)]
                points = [0] + cuts + [len(value)]
                pieces = [(a, b) for a, b in zip(points, points[1:]) if value[a:b].strip()]
            atoms.extend((span.start + block.start() + a, span.start + block.start() + b) for a, b in pieces)
            cursor = block.end()
        return [(a, b) for a, b in atoms if body[a:b].strip()]

    def split(self, body: str, span: Span) -> list[Span]:
        atoms = self._atoms(body, span)
        if len(atoms) < 3:
            return self._pack(body, span)
        windows: list[str] = []
        w = self.config.sentence_window
        for i in range(len(atoms)):
            windows.append(self.config.embedding_prefix + " ".join(body[atoms[j][0]:atoms[j][1]].strip()
                          for j in range(max(0, i-w), min(len(atoms), i+w+1))))
        vectors = np.asarray(self._model().encode(windows, batch_size=self.config.embedding_batch_size,
                            normalize_embeddings=True, show_progress_bar=False))
        sims = np.sum(vectors[:-1] * vectors[1:], axis=1)
        threshold = float(np.percentile(sims, self.config.breakpoint_percentile))
        cuts = [i + 1 for i, sim in enumerate(sims) if sim < threshold]
        groups: list[list[int]] = []
        boundaries = [0] + cuts + [len(atoms)]
        groups = [list(range(a, b)) for a, b in zip(boundaries, boundaries[1:]) if b > a]
        # Repeatedly bisect oversized groups at weakest adjacent similarity.
        pending = list(groups)
        groups = []
        while pending:
            group = pending.pop(0)
            start, end = atoms[group[0]][0], atoms[group[-1]][1]
            if self.count_tokens(body[start:end]) <= self.config.max_length:
                groups.append(group)
            elif len(group) > 1:
                local = int(np.argmin(sims[group[0]:group[-1]])) + group[0]
                pending[0:0] = [group[:local-group[0]+1], group[local-group[0]+1:]]
            else:
                groups.extend([[group[0]]])
        result = [Span(atoms[g[0]][0], atoms[g[-1]][1], span.level, span.title, span.path,
                       self.count_tokens(body[atoms[g[0]][0]:atoms[g[-1]][1]]),
                       metadata_extra={"parent_section_start": span.start}) for g in groups]
        # Hard split any oversized indivisible atom by tiktoken windows.
        final: list[Span] = []
        for sub in result:
            if sub.n_tokens <= self.config.max_length:
                final.append(sub)
            else:
                final.extend(self._hard_split(body, sub))
        for index, sub in enumerate(final, 1):
            sub.metadata_extra.update(sub_index=index, sub_total=len(final))
        return final

    def _hard_split(self, body: str, span: Span) -> list[Span]:
        text = body[span.start:span.end]
        tokens = self.encode_tokens(text)
        result: list[Span] = []
        cursor = 0
        while cursor < len(tokens):
            end_token = min(cursor + self.config.max_length, len(tokens))
            part = self.decode_tokens(tokens[cursor:end_token])
            # Prefer a nearby whitespace boundary while preserving exact source offsets.
            if end_token < len(tokens) and " " in part:
                part = part.rsplit(" ", 1)[0] + " "
            if not part:
                part = self.decode_tokens(tokens[cursor:cursor + 1])
            a = span.start + text.find(part, 0 if not result else result[-1].end - span.start)
            b = a + len(part)
            result.append(Span(a, b, span.level, span.title, span.path, self.count_tokens(part),
                               metadata_extra={"parent_section_start": span.start}))
            cursor += max(1, len(self.encode_tokens(part)))
        return result

    def _pack(self, body: str, span: Span) -> list[Span]:
        text = body[span.start:span.end]
        tokens = self.encode_tokens(text)
        result: list[Span] = []
        pos = 0
        while pos < len(tokens):
            segment = self.decode_tokens(tokens[pos:pos+self.config.max_length])
            begin = text.find(segment, 0 if not result else result[-1].end-span.start)
            end = begin + len(segment)
            result.append(Span(span.start+begin, span.start+end, span.level, span.title, span.path,
                               self.count_tokens(segment), metadata_extra={"parent_section_start": span.start}))
            pos += len(self.encode_tokens(segment))
        return result
