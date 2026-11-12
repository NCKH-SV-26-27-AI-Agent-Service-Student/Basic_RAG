import argparse, json
from pathlib import Path
from chunking.rag_app.settings import Settings
from chunking.rag_app.embedder import SentenceTransformerEmbedder
from chunking.rag_app.index_store import VectorIndex
from chunking.rag_app.retriever import Retriever


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--golden", default="eval/golden.jsonl")
    p.add_argument("--index-dir")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--expand-neighbors", type=int, default=0)
    a = p.parse_args()
    s = Settings()
    e = SentenceTransformerEmbedder(
        s.retrieval_embedding_model,
        query_prefix=s.query_prefix,
        passage_prefix=s.passage_prefix,
        device=s.embedding_device,
        batch_size=s.embedding_batch_size,
    )
    idx = VectorIndex.load(
        Path(a.index_dir) if a.index_dir else s.index_dir, expected_embedder_name=e.name
    )
    r = Retriever(idx, e)
    rows = [json.loads(x) for x in Path(a.golden).read_text().splitlines() if x.strip()]
    hits = {k: 0 for k in (1, 3, 5)}
    rr = 0
    fails = []
    for row in rows:
        found = r.retrieve(
            row["question"], top_k=max(a.top_k, 5), expand_neighbors=a.expand_neighbors
        )
        rank = next(
            (
                i
                for i, x in enumerate(found, 1)
                if x.chunk.document_id == row["expected_document_id"]
                and x.chunk.heading_path.startswith(row["expected_heading_path"])
            ),
            None,
        )
        for k in hits:
            if rank and rank <= k:
                hits[k] += 1
        rr += 1 / rank if rank and rank <= 5 else 0
        if not rank:
            fails.append(
                {
                    "question": row["question"],
                    "top3": [x.chunk.heading_path for x in found[:3]],
                }
            )
    n = max(len(rows), 1)
    print(
        json.dumps(
            {
                "hit_at_k": {f"hit@{k}": v / n for k, v in hits.items()},
                "mrr@5": rr / n,
                "failed": fails,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
