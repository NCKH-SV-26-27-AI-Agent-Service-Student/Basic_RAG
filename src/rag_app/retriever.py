from dataclasses import dataclass
from typing import Literal
from .index_store import VectorIndex
from .embedder import Embedder

@dataclass
class RetrievedChunk:
    chunk: object
    score: float | None
    role: Literal["hit", "neighbor"]

class Retriever:
    def __init__(self, index: VectorIndex, embedder: Embedder): self.index, self.embedder = index, embedder
    def retrieve(self, query, *, top_k=5, document_ids=None, min_score=None, expand_neighbors=0):
        q=self.embedder.embed_query(query); rows=self.index.search(q, top_k, document_ids=document_ids)
        result=[]; roles={}
        for i,score in rows:
            if min_score is not None and score < min_score: continue
            chunk=self.index.get(i); result.append(RetrievedChunk(chunk,score,"hit")); roles[chunk.chunk_id]="hit"
            for attr in ("prev_link","next_link"):
                link=getattr(chunk,attr)
                for _ in range(expand_neighbors):
                    neighbor=self.index.get_by_chunk_id(link) if link else None
                    if not neighbor or neighbor.document_id != chunk.document_id: break
                    if neighbor.chunk_id not in roles:
                        roles[neighbor.chunk_id]="neighbor"; result.append(RetrievedChunk(neighbor,None,"neighbor"))
                    link=getattr(neighbor,attr)
        # Preserve hit role if encountered as neighbor earlier.
        return result
