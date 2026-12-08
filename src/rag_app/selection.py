def select_windows(windows, *, top_k, max_context_tokens, min_rerank_score=None, reranked=False):
    pool = list(windows)
    below_threshold = False
    if min_rerank_score is not None and min_rerank_score > 0 and reranked:
        before = pool
        pool = [w for w in pool if w.rerank_score is not None and w.rerank_score >= min_rerank_score]
        below_threshold = bool(before) and not pool
    selected = []
    for window in pool[:top_k]:
        if max_context_tokens is not None and selected and sum(w.n_tokens for w in selected) + window.n_tokens > max_context_tokens:
            break
        selected.append(window)
    return selected, below_threshold
