from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from src.rag_config import EMBEDDINGS_MODEL


class E5Embeddings(Embeddings):
    """Embeddings wrapper that enforces E5 query/passage prefixing.

    This is critical for E5 models to behave as intended for retrieval.
    """

    def __init__(self, model_name: str = EMBEDDINGS_MODEL):
        self._inner = HuggingFaceEmbeddings(
            model_name=model_name,
            encode_kwargs={"normalize_embeddings": True},
        )

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(f"query: {text}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed_documents([f"passage: {t}" for t in texts])


def get_embeddings() -> Embeddings:
    return E5Embeddings()
