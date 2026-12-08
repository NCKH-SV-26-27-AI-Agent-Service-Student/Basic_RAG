import time
from starlette.concurrency import run_in_threadpool
from src.api.schemas import QueryResponse, SourceItem, Timing
from .prompt import build_messages, parse_citations
from .selection import select_windows


class RagService:
    def __init__(self, retriever, llm, settings):
        self.retriever, self.llm, self.settings = retriever, llm, settings

    async def answer(self, req, request_id):
        start = time.perf_counter()
        result = await run_in_threadpool(
            self.retriever.retrieve, req.query, top_k=req.top_k,
            document_ids=set(req.document_ids) if req.document_ids else None,
            min_score=req.min_score, expand_neighbors=req.expand_neighbors,
            mode=getattr(req, "retrieval_mode", None), rerank=getattr(req, "rerank", None),
        )
        reranked = result.reranked
        threshold = getattr(req, "min_rerank_score", None)
        if threshold is None: threshold = getattr(self.settings, "rerank_min_score", None)
        use_llm_context = bool(req.generate and self.llm)
        selected, below = select_windows(result.windows, top_k=req.top_k,
            max_context_tokens=self.settings.max_context_tokens if use_llm_context else None,
            min_rerank_score=threshold, reranked=reranked)
        warnings = list(result.warnings)
        if below: warnings.append("below_rerank_threshold")
        status = "no_context" if below or not selected else "retrieval_only"
        answer = None; cited=[]; generate_ms=None
        if selected and use_llm_context:
            t0=time.perf_counter()
            answer=await self.llm.generate(build_messages(req.query, selected))
            generate_ms=(time.perf_counter()-t0)*1000
            cited=parse_citations(answer,len(selected)); status="answered"
        elif selected and req.generate and not self.llm:
            warnings.append("llm_not_configured")
        sources=[]
        for rank, w in enumerate(selected, 1):
            c=w.lead
            sources.append(SourceItem(rank=rank,role="hit",score=w.rerank_score if w.rerank_score is not None else w.fused_score,
                chunk_id=c.chunk_id,short_id=c.short_id,document_id=w.document_id,section=c.section,
                heading_path=c.heading_path,hierarchy_level=c.hierarchy_level,start_offset=w.start_offset,
                end_offset=w.end_offset,page_number=c.page_number,n_tokens=w.n_tokens,text=w.text if req.include_context_text else None,
                chunk_ids=[x.chunk_id for x in w.chunks],hit_chunk_ids=list(w.hit_ids),dense_score=w.dense_score,
                bm25_score=w.bm25_score,fused_score=w.fused_score,rerank_score=w.rerank_score))
        return QueryResponse(request_id=request_id,query=req.query,answer=answer,answer_status=status,cited_ranks=cited,
            sources=sources,warnings=warnings,embedding_model=self.retriever.embedder.name,
            llm_model=self.llm.model if self.llm else None,retrieval_mode=result.mode,reranker_model=result.reranker_model,
            timing_ms=Timing(retrieve_ms=result.retrieve_ms,rerank_ms=result.rerank_ms,generate_ms=generate_ms,total_ms=(time.perf_counter()-start)*1000))
