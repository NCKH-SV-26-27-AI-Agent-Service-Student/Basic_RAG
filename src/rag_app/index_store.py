import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from src.chunking.md_chunker import Chunk


class VectorIndex:
    collection_name = "chunks"

    def __init__(
        self, chunks: list[Chunk], embeddings=None, manifest=None, collection=None
    ):
        self.chunks = chunks
        self.embeddings = (
            np.asarray(embeddings, dtype=np.float32) if embeddings is not None else None
        )
        self.manifest = manifest or {}
        self.collection = collection
        self.by_id = {chunk.chunk_id: index for index, chunk in enumerate(chunks)}

    @classmethod
    def build(cls, chunks, embedder, *, embed_with_heading=True):
        texts = [
            (
                f"{chunk.heading_path}\n\n"
                if embed_with_heading and chunk.heading_path
                else ""
            )
            + chunk.text
            for chunk in chunks
        ]
        vectors = (
            embedder.embed_passages(texts)
            if texts
            else np.empty((0, embedder.dim), np.float32)
        )
        manifest = {
            "schema_version": 2,
            "storage": "chromadb",
            "embedding_model": embedder.name,
            "embedding_provider": getattr(embedder, "provider", "local"),
            "dim": embedder.dim,
            "n_chunks": len(chunks),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "embed_with_heading": embed_with_heading,
        }
        return cls(chunks, vectors, manifest)

    def save(self, directory: Path):
        import chromadb

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(directory))
        collection = client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        if self.chunks:
            collection.add(
                ids=[chunk.chunk_id for chunk in self.chunks],
                embeddings=self.embeddings.tolist(),
                documents=[chunk.text for chunk in self.chunks],
                metadatas=[
                    {
                        "document_id": chunk.document_id,
                        "chunk_json": json.dumps(chunk.to_dict(), ensure_ascii=False),
                    }
                    for chunk in self.chunks
                ],
            )
        self.collection = collection
        self.manifest["schema_version"] = 2
        self.manifest["storage"] = "chromadb"
        (directory / "manifest.json").write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path, *, expected_embedder_name=None):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        if (
            expected_embedder_name
            and manifest["embedding_model"] != expected_embedder_name
        ):
            raise ValueError(
                f"Index uses {manifest['embedding_model']}, expected {expected_embedder_name}"
            )
        if manifest.get("storage") == "chromadb":
            return cls._load_chroma(directory, manifest)
        return cls._load_legacy(directory, manifest)

    @classmethod
    def _load_chroma(cls, directory, manifest):
        import chromadb

        client = chromadb.PersistentClient(path=str(directory))
        collection = client.get_collection(name=cls.collection_name)
        stored = collection.get(include=["metadatas"])
        chunks = [
            Chunk(**json.loads(metadata["chunk_json"]))
            for metadata in stored["metadatas"]
        ]
        return cls(chunks, manifest=manifest, collection=collection)

    @classmethod
    def _load_legacy(cls, directory, manifest):
        chunks = [
            Chunk(**json.loads(line))
            for line in (directory / "chunks.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        vectors = np.load(directory / "embeddings.npy", mmap_mode="r")
        if vectors.shape != (len(chunks), manifest["dim"]):
            raise ValueError("Index dimensions do not match manifest/chunks")
        return cls(chunks, vectors, manifest)

    def search(self, qvec, top_k, *, document_ids=None):
        if not self.chunks or top_k <= 0:
            return []
        if self.collection is None:
            candidates = [
                index
                for index, chunk in enumerate(self.chunks)
                if document_ids is None or chunk.document_id in document_ids
            ]
            if not candidates:
                return []
            scores = self.embeddings[candidates] @ np.asarray(qvec, dtype=np.float32)
            return [
                (candidates[index], float(scores[index]))
                for index in sorted(
                    range(len(candidates)),
                    key=lambda item: (-float(scores[item]), candidates[item]),
                )[:top_k]
            ]

        where = {"document_id": {"$in": list(document_ids)}} if document_ids else None
        result = self.collection.query(
            query_embeddings=[np.asarray(qvec, dtype=np.float32).tolist()],
            n_results=min(top_k, len(self.chunks)),
            where=where,
            include=["distances"],
        )
        rows = []
        for chunk_id, distance in zip(result["ids"][0], result["distances"][0]):
            index = self.by_id[chunk_id]
            rows.append((index, 1.0 - float(distance)))
        return rows

    def dense_scores(self, qvec, indices):
        indices = list(indices)
        if not indices:
            return {}
        if any(i < 0 or i >= len(self.chunks) for i in indices):
            raise KeyError("Chunk index outside VectorIndex")
        if self.collection is None:
            vals = self.embeddings[indices] @ np.asarray(qvec, dtype=np.float32)
            return {i: float(v) for i, v in zip(indices, vals)}
        ids = [self.chunks[i].chunk_id for i in indices]
        got = self.collection.get(ids=ids, include=["embeddings"])
        vectors = {chunk_id: vec for chunk_id, vec in zip(got["ids"], got["embeddings"])}
        missing = set(ids) - set(vectors)
        if missing:
            raise KeyError(f"Chunks missing from Chroma collection: {sorted(missing)}")
        q = np.asarray(qvec, dtype=np.float32)
        return {i: float(np.asarray(vectors[self.chunks[i].chunk_id], dtype=np.float32) @ q) for i in indices}

    def get(self, idx):
        return self.chunks[idx]

    def get_by_chunk_id(self, chunk_id):
        index = self.by_id.get(chunk_id)
        return self.chunks[index] if index is not None else None

    @property
    def n_chunks(self):
        return len(self.chunks)
