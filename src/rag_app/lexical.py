"""Vietnamese-aware lexical retrieval backed by bm25s."""
import re
import time
import unicodedata

import numpy as np


def vi_tokenize(text: str) -> list[str]:
    words = re.findall(r"\w+", unicodedata.normalize("NFC", text).lower())
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


class BM25Index:
    def __init__(self, chunks, *, embed_with_heading=True, k1=1.5, b=0.75):
        self.chunks = chunks
        self.corpus_tokens = [vi_tokenize((f"{c.heading_path}\n\n" if embed_with_heading and c.heading_path else "") + c.text) for c in chunks]
        self.bm25 = None
        if self.corpus_tokens:
            started = time.perf_counter()
            from bm25s import BM25
            self.bm25 = BM25(k1=k1, b=b)
            self.bm25.index(self.corpus_tokens, show_progress=False)
            import logging
            logging.getLogger(__name__).info("Built BM25 index for %d chunks in %.1f ms", len(chunks), (time.perf_counter()-started)*1000)

    def scores(self, query, *, document_ids=None):
        if self.bm25 is None:
            return np.zeros(len(self.chunks), dtype=np.float32)
        tokens = [t for t in vi_tokenize(query) if t in self.bm25.vocab_dict]
        if not tokens:
            return np.zeros(len(self.chunks), dtype=np.float32)
        kwargs = {}
        if document_ids is not None:
            kwargs["weight_mask"] = np.asarray([1.0 if c.document_id in document_ids else 0.0 for c in self.chunks], dtype=np.float32)
        return np.asarray(self.bm25.get_scores(tokens, **kwargs), dtype=np.float32).reshape(-1)

    def search(self, query, top_k, *, document_ids=None):
        if top_k <= 0 or self.bm25 is None:
            return []
        scores = self.scores(query, document_ids=document_ids)
        ids = [i for i, score in enumerate(scores) if score > 0]
        return [(i, float(scores[i])) for i in sorted(ids, key=lambda i: (-float(scores[i]), i))[:top_k]]
