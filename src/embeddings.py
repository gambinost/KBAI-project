from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from src.rag_config import EMBEDDINGS_MODEL


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDINGS_MODEL)


def embed_query(text: str) -> list[float]:
    # E5 rule: prefix queries with "query: ".
    vec = get_embedding_model().encode(f"query: {text}", normalize_embeddings=True)
    return vec.tolist()  # numpy -> python list


def embed_passages(texts: list[str]) -> list[list[float]]:
    # E5 rule: prefix documents with "passage: ".
    vecs = get_embedding_model().encode(
        [f"passage: {t}" for t in texts], normalize_embeddings=True
    )
    return [v.tolist() for v in vecs]
