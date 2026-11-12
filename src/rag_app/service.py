import time
from starlette.concurrency import run_in_threadpool
from src.api.schemas import QueryResponse, SourceItem, Timing
from .prompt import build_messages, parse_citations

class RagService:
    def __init__(self,retriever,llm,settings): self.retriever,self.llm,self.settings=retriever,llm,settings
    async def answer(self,req,request_id):
        start=time.perf_counter(); t0=start
        items=await run_in_threadpool(self.retriever.retrieve,req.query,top_k=req.top_k,document_ids=set(req.document_ids) if req.document_ids else None,min_score=req.min_score,expand_neighbors=req.expand_neighbors)
        retrieve_ms=(time.perf_counter()-t0)*1000; answer=None; status="no_context" if not items else "retrieval_only"; cited=[]; generate_ms=None; warnings=[]
        if items and req.generate and self.llm:
            selected=[]; tokens=0
            for item in items:
                n=item.chunk.n_tokens
                if selected and tokens+n>self.settings.max_context_tokens: break
                selected.append(item); tokens+=n
            t0=time.perf_counter(); answer=await self.llm.generate(build_messages(req.query,selected)); generate_ms=(time.perf_counter()-t0)*1000
            cited=parse_citations(answer,len(selected)); items=selected; status="answered"
        elif items and req.generate and not self.llm: warnings.append("llm_not_configured")
        sources=[SourceItem(rank=i,role=x.role,score=x.score,chunk_id=x.chunk.chunk_id,short_id=x.chunk.short_id,document_id=x.chunk.document_id,section=x.chunk.section,heading_path=x.chunk.heading_path,hierarchy_level=x.chunk.hierarchy_level,start_offset=x.chunk.start_offset,end_offset=x.chunk.end_offset,page_number=x.chunk.page_number,n_tokens=x.chunk.n_tokens,text=x.chunk.text if req.include_context_text else None) for i,x in enumerate(items,1)]
        return QueryResponse(request_id=request_id,query=req.query,answer=answer,answer_status=status,cited_ranks=cited,sources=sources,warnings=warnings,embedding_model=self.retriever.embedder.name,llm_model=self.llm.model if self.llm else None,timing_ms=Timing(retrieve_ms=retrieve_ms,generate_ms=generate_ms,total_ms=(time.perf_counter()-start)*1000))
