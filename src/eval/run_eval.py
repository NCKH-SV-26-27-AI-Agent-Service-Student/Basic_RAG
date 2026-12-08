import argparse, json, subprocess, time, statistics
from pathlib import Path
from src.rag_app.settings import Settings
from src.rag_app.embedder import create_retrieval_embedder
from src.rag_app.index_store import VectorIndex
from src.rag_app.retriever import Retriever


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--golden", default="src/eval/golden.jsonl")
    p.add_argument("--index-dir")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--expand-neighbors", type=int)
    p.add_argument("--mode", choices=["dense", "hybrid"])
    p.add_argument("--alpha", type=float)
    p.add_argument("--out")
    a = p.parse_args()
    overrides = {}
    if a.mode: overrides["retrieval_mode"] = a.mode
    if a.alpha is not None: overrides["hybrid_alpha"] = a.alpha
    s = Settings(**overrides)
    e = create_retrieval_embedder(s)
    idx = VectorIndex.load(
        Path(a.index_dir) if a.index_dir else s.index_dir, expected_embedder_name=e.name
    )
    r = Retriever(idx, e, s)
    rows = [json.loads(x) for x in Path(a.golden).read_text().splitlines() if x.strip()]
    hits = {k: 0 for k in (1, 3, 5)}
    rr = 0
    fails = []
    latencies=[]; per_question=[]
    for row in rows:
        t0=time.perf_counter()
        retrieval = r.retrieve(row["question"], top_k=max(a.top_k, 5), expand_neighbors=a.expand_neighbors, mode=a.mode)
        found = retrieval.windows
        latency=(time.perf_counter()-t0)*1000; latencies.append(latency)
        expected_doc = row.get("expected_document_id")
        expected_heading = row.get("expected_heading_path", "")
        rank = next((i for i, w in enumerate(found, 1) if expected_doc is not None and w.document_id == expected_doc and any(c.heading_path.startswith(expected_heading) for c in w.chunks)), None)
        for k in hits:
            if rank and rank <= k:
                hits[k] += 1
        rr += 1 / rank if rank and rank <= 5 else 0
        per_question.append({"id":row.get("id"),"first_relevant_rank":rank,"latency_ms":latency,"top3":[{"document_id":x.document_id,"heading_path":x.lead.heading_path} for x in found[:3]],"_document_ids":[x.document_id for x in found]})
        if not rank:
            fails.append(
                {
                    "question": row["question"],
                    "top3": [x.lead.heading_path for x in found[:3]],
                }
            )
    def pct(p): return sorted(latencies)[min(int((len(latencies)-1)*p),len(latencies)-1)] if latencies else 0
    answerable=[x for x in rows if x.get("expected_document_id") is not None]; denom=max(len(answerable),1)
    question_results={q.get("id"):q for q in per_question}
    doc_hits={k:sum(row["expected_document_id"] in question_results.get(row.get("id"),{}).get("_document_ids",[])[:k] for row in answerable)/denom for k in (1,3,5)}
    for q in per_question: q.pop("_document_ids",None)
    output={"config":{"mode":a.mode or s.retrieval_mode,"alpha":a.alpha if a.alpha is not None else s.hybrid_alpha,"top_k":a.top_k,"expand_neighbors":a.expand_neighbors,"embedding_model":e.name,"n_chunks":idx.n_chunks,"git_commit":subprocess.run(["git","rev-parse","--short","HEAD"],capture_output=True,text=True).stdout.strip() or None},"metrics":{**{f"doc_hit@{k}":v for k,v in doc_hits.items()},**{f"section_hit@{k}":hits[k]/denom for k in hits},"mrr@5":rr/denom,"latency_ms":{"p50":pct(.5),"p95":pct(.95)}},"per_question":per_question,"failed":[x.get("id") for x in rows if x.get("expected_document_id") and not any(q["id"]==x.get("id") and q["first_relevant_rank"] for q in per_question)]}
    rendered=json.dumps(output,ensure_ascii=False,indent=2)
    if a.out: Path(a.out).parent.mkdir(parents=True,exist_ok=True); Path(a.out).write_text(rendered+"\n",encoding="utf-8")
    else: print(rendered)


if __name__ == "__main__":
    main()
