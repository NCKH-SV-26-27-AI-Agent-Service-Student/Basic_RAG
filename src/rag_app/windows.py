from dataclasses import dataclass, field
from hashlib import sha1
import unicodedata


def content_key(chunk):
    text = unicodedata.normalize("NFC", chunk.text).lower()
    return sha1(" ".join(text.split()).encode("utf-8")).hexdigest()


@dataclass
class Candidate:
    index: int
    dense_score: float | None
    bm25_score: float | None
    fused_score: float


def dedup_candidates(cands, chunks, enabled=True):
    if not enabled:
        return list(cands), {}
    used = {}
    kept = []
    for candidate in cands:
        key = content_key(chunks[candidate.index])
        if key not in used:
            kept.append(candidate)
            used[key] = chunks[candidate.index].chunk_id
    return kept, used


@dataclass
class ContextWindow:
    document_id: str
    chunks: list
    hit_ids: list[str]
    dense_score: float | None
    bm25_score: float | None
    fused_score: float
    rerank_score: float | None = None
    _hit_candidates: dict = field(default_factory=dict, repr=False)

    @property
    def lead(self):
        return next(c for c in self.chunks if c.chunk_id == self.hit_ids[0])

    @property
    def text(self):
        result = self.chunks[0].text
        for prev, cur in zip(self.chunks, self.chunks[1:]):
            result += ("" if prev.end_offset == cur.start_offset else "\n\n") + cur.text
        return result

    @property
    def rerank_text(self):
        return (f"{self.lead.heading_path}\n\n" if self.lead.heading_path else "") + self.text

    @property
    def n_tokens(self):
        return sum(c.n_tokens for c in self.chunks)

    @property
    def start_offset(self): return self.chunks[0].start_offset
    @property
    def end_offset(self): return self.chunks[-1].end_offset

    def merge_hit(self, chunk, candidate):
        self.hit_ids.append(chunk.chunk_id)
        self._hit_candidates[chunk.chunk_id] = candidate
        self._refresh_scores()

    def _refresh_scores(self):
        ordered = sorted(self._hit_candidates.items(), key=lambda x: (-x[1].fused_score, x[1].index))
        self.hit_ids = [chunk_id for chunk_id, _ in ordered]
        candidates = [c for _, c in ordered]
        self.fused_score = max(c.fused_score for c in candidates)
        dense = [c.dense_score for c in candidates if c.dense_score is not None]
        bm25 = [c.bm25_score for c in candidates if c.bm25_score is not None]
        self.dense_score = max(dense) if dense else None
        self.bm25_score = max(bm25) if bm25 else None

def build_windows(cands, index, *, neighbors, max_tokens, used_keys=None, dedup_enabled=True):
    used_keys = dict(used_keys or {})
    owner, windows = {}, []
    for candidate in cands:
        hit = index.get(candidate.index)
        if hit.chunk_id in owner:
            owner[hit.chunk_id].merge_hit(hit, candidate)
            continue
        w = ContextWindow(hit.document_id, [hit], [hit.chunk_id], candidate.dense_score, candidate.bm25_score, candidate.fused_score, _hit_candidates={hit.chunk_id: candidate})
        frontiers = {"prev_link": hit, "next_link": hit}
        for _ in range(neighbors):
            options = []
            for side in ("prev_link", "next_link"):
                edge = frontiers.get(side)
                neighbor = index.get_by_chunk_id(getattr(edge, side)) if edge and getattr(edge, side) else None
                if neighbor is None or neighbor.document_id != hit.document_id or neighbor.chunk_id in owner or (dedup_enabled and content_key(neighbor) in used_keys and used_keys[content_key(neighbor)] != neighbor.chunk_id):
                    frontiers.pop(side, None)
                else:
                    options.append((side, neighbor))
            for side, neighbor in sorted(options, key=lambda x: (x[1].n_tokens, x[0] != "prev_link")):
                if w.n_tokens + neighbor.n_tokens <= max_tokens:
                    w.chunks.append(neighbor)
                    frontiers[side] = neighbor
                    if dedup_enabled: used_keys.setdefault(content_key(neighbor), neighbor.chunk_id)
                else:
                    frontiers.pop(side, None)
        w.chunks.sort(key=lambda c: c.start_offset)
        for chunk in w.chunks: owner[chunk.chunk_id] = w
        windows.append(w)
    return windows
