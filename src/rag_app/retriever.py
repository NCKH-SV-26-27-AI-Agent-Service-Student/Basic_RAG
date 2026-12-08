from dataclasses import dataclass, field
from typing import Literal
import logging
import threading
import time
import math

from .index_store import VectorIndex
from .embedder import Embedder
from .lexical import BM25Index
from .windows import Candidate, dedup_candidates, build_windows


@dataclass
class RetrievalResult:
    windows: list
    mode: Literal["dense", "hybrid"]
    reranked: bool = False
    reranker_model: str | None = None
    warnings: list[str] = field(default_factory=list)
    retrieve_ms: float = 0.0
    rerank_ms: float | None = None


class Reranker:
    def __init__(self, model, name, batch_size=16):
        self.model, self.name = model, name
        self.batch_size = batch_size
        self._lock = threading.Lock()

    def score(self, query, texts):
        with self._lock:
            values = self.model.predict([(query, text) for text in texts], batch_size=self.batch_size, show_progress_bar=False)
            result = []
            for value in values:
                score = float(value)
                # Binary cross encoders commonly return logits; expose comparable probabilities.
                if score < 0.0 or score > 1.0:
                    score = 1.0 / (1.0 + math.exp(-max(-80.0, min(80.0, score))))
                result.append(score)
            return result


def load_reranker(settings):
    try:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder(settings.reranker_model, device=settings.reranker_device, max_length=settings.rerank_max_length)
        result = Reranker(model, settings.reranker_model, settings.rerank_batch_size)
        logging.getLogger(__name__).info("Loaded reranker %s", settings.reranker_model)
        return result
    except Exception:
        logging.getLogger(__name__).exception("Could not load reranker %s", settings.reranker_model)
        return None


class Retriever:
    def __init__(self, index: VectorIndex, embedder: Embedder, settings=None, reranker=None):
        self.index, self.embedder, self.settings, self.reranker = index, embedder, settings, reranker
        self.bm25 = BM25Index(index.chunks, embed_with_heading=index.manifest.get("embed_with_heading", True), k1=getattr(settings, "bm25_k1", 1.5), b=getattr(settings, "bm25_b", 0.75))

    def candidates(self, query, *, top_k, document_ids=None, min_score=None, mode=None):
        mode = mode or getattr(self.settings, "retrieval_mode", "dense")
        qvec = self.embedder.embed_query(query)
        if mode == "dense":
            rows = self.index.search(qvec, top_k, document_ids=document_ids)
            return [Candidate(i, score, None, score) for i, score in rows if min_score is None or score >= min_score]
        dense_n = max(getattr(self.settings, "dense_candidates", 30), top_k)
        bm25_n = max(getattr(self.settings, "bm25_candidates", 30), top_k)
        dense_rows = self.index.search(qvec, dense_n, document_ids=document_ids)
        dense = dict(dense_rows)
        # min_score applies only to dense-origin candidates.
        if min_score is not None:
            dense = {i: score for i, score in dense.items() if score >= min_score}
        lexical_rows = self.bm25.search(query, bm25_n, document_ids=document_ids)
        bm25 = dict(lexical_rows)
        indices = sorted(set(dense) | set(bm25))
        dense.update(self.index.dense_scores(qvec, indices))
        dvals = [dense[i] for i in indices]
        bvals = [bm25.get(i, 0.0) for i in indices]
        def norm(value, values):
            if not values: return 0.0
            low, high = min(values), max(values)
            return 1.0 if high == low else (value-low)/(high-low)
        alpha = getattr(self.settings, "hybrid_alpha", 0.5)
        rows = [Candidate(i, dense[i], bm25.get(i), alpha*norm(dense[i], dvals)+(1-alpha)*norm(bm25.get(i, 0), bvals)) for i in indices]
        return sorted(rows, key=lambda c: (-c.fused_score, c.index))

    def retrieve(self, query, *, top_k=5, document_ids=None, min_score=None, expand_neighbors=None, mode=None, rerank=None):
        started = time.perf_counter()
        mode = mode or getattr(self.settings, "retrieval_mode", "dense")
        candidate_k = max(top_k, getattr(self.settings, "dense_candidates", top_k), getattr(self.settings, "bm25_candidates", top_k)) if mode == "hybrid" else top_k
        candidates = self.candidates(query, top_k=candidate_k, document_ids=document_ids, min_score=min_score, mode=mode)
        candidates, used = dedup_candidates(candidates, self.index.chunks, getattr(self.settings, "dedup_content", True))
        neighbors = getattr(self.settings, "expand_neighbors", 0) if expand_neighbors is None else expand_neighbors
        windows = build_windows(candidates, self.index, neighbors=neighbors, max_tokens=getattr(self.settings, "expand_max_tokens", 512), used_keys=used, dedup_enabled=getattr(self.settings, "dedup_content", True))
        retrieve_ms = (time.perf_counter()-started)*1000
        result = RetrievalResult(windows, mode, retrieve_ms=retrieve_ms)
        want = getattr(self.settings, "reranker_enabled", False) if rerank is None else rerank
        if want and windows:
            if self.reranker is None:
                result.warnings.append("reranker_unavailable")
            else:
                limit = getattr(self.settings, "rerank_max_candidates", 0)
                head = windows[:limit] if limit > 0 else windows
                tail = windows[len(head):]
                t0 = time.perf_counter()
                try:
                    scores = self.reranker.score(query, [w.rerank_text for w in head])
                    if len(scores) != len(head): raise ValueError("Reranker returned wrong number of scores")
                    for window, score in zip(head, scores): window.rerank_score = score
                    head = sorted(enumerate(head), key=lambda x: (-x[1].rerank_score, -x[1].fused_score, x[0]))
                    result.windows = [w for _, w in head] + tail
                    result.reranked = True
                    result.reranker_model = self.reranker.name
                except Exception:
                    logging.getLogger(__name__).warning("Reranking failed", exc_info=True)
                    result.warnings.append("rerank_failed")
                result.rerank_ms = (time.perf_counter()-t0)*1000
        return result
