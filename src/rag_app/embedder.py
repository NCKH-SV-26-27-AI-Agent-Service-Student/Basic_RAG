from typing import Protocol
import httpx
import numpy as np


class Embedder(Protocol):
    dim: int
    name: str

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """E5 embedder with distinct query and passage prefixes."""

    def __init__(
        self,
        model_name: str,
        *,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
        device: str | None = None,
        batch_size: int = 32,
    ):
        from sentence_transformers import SentenceTransformer

        self.name, self.query_prefix, self.passage_prefix, self.batch_size = (
            model_name,
            query_prefix,
            passage_prefix,
            batch_size,
        )
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()

    def _encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text])[0]


class OpenAICompatibleEmbedder:
    """Embedding client for OpenAI and compatible /embeddings endpoints."""

    provider = "openai_compatible"

    def __init__(
        self,
        model_name: str,
        base_url: str,
        *,
        api_key: str | None = None,
        query_prefix: str = "",
        passage_prefix: str = "",
        timeout: float = 60.0,
        batch_size: int = 32,
        dimension: int | None = None,
    ):
        self.name = f"openai_compatible/{model_name}"
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.query_prefix, self.passage_prefix = query_prefix, passage_prefix
        self.batch_size = batch_size
        self.dim = dimension or 0
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.Client(timeout=timeout, headers=headers)

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        response = self.client.post(
            f"{self.base_url}/embeddings",
            json={"model": self.model_name, "input": texts},
        )
        response.raise_for_status()
        data = response.json().get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise ValueError("Embedding API returned an invalid data array")
        ordered = sorted(data, key=lambda item: item.get("index", 0))
        vectors = np.asarray([item["embedding"] for item in ordered], dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Embedding API returned invalid vectors")
        if self.dim and vectors.shape[1] != self.dim:
            raise ValueError(
                f"Embedding dimension changed from {self.dim} to {vectors.shape[1]}"
            )
        self.dim = int(vectors.shape[1])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Embedding API returned a zero vector")
        return vectors / norms

    def _embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        batches = [
            self._embed_batch(texts[i : i + self.batch_size])
            for i in range(0, len(texts), self.batch_size)
        ]
        return np.concatenate(batches, axis=0)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.passage_prefix + text for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self.query_prefix + text])[0]

    def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
        return self._embed(sentences)

    def close(self) -> None:
        self.client.close()


def create_retrieval_embedder(settings):
    model_name = settings.embedding_model or settings.retrieval_embedding_model
    common = {
        "query_prefix": settings.query_prefix,
        "passage_prefix": settings.passage_prefix,
        "batch_size": settings.embedding_batch_size,
    }
    if settings.embedding_provider == "local":
        return SentenceTransformerEmbedder(
            model_name,
            device=settings.embedding_device,
            **common,
        )
    if not settings.embedding_base_url:
        raise ValueError("RAG_EMBEDDING_BASE_URL is required for API embeddings")
    return OpenAICompatibleEmbedder(
        model_name,
        settings.embedding_base_url,
        api_key=settings.embedding_api_key,
        timeout=settings.embedding_timeout_s,
        **common,
    )
