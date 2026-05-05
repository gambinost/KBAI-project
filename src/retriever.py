from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.chroma_store import get_collection, query as chroma_query
from src.embeddings import embed_query
from src.kb_document import KBDocument
from src.rag_config import SIMILARITY_THRESHOLD


def get_vectorstore():
    """Compatibility helper for admin/debug endpoints.

    In old-way this returns a raw Chroma collection (not a LangChain vectorstore).
    """

    return get_collection()


def _parse_query_result(result: dict[str, Any]) -> list[KBDocument]:
    documents = (result.get("documents") or [[]])[0] or []
    metadatas = (result.get("metadatas") or [[]])[0] or []
    distances = (result.get("distances") or [[]])[0] or []

    out: list[KBDocument] = []
    for text, meta, dist in zip(documents, metadatas, distances):
        # With cosine space, Chroma returns distance ~= 1 - cosine_similarity.
        similarity = 1.0 - float(dist)
        out.append(
            KBDocument(
                page_content=text,
                metadata=meta or {},
                score=similarity,
            )
        )
    return out


def similarity_search_with_relevance_scores(
    query: str, k: int = 5
) -> list[tuple[KBDocument, float]]:
    """Return (doc, similarity) pairs in [0,1] (larger is better)."""

    q_emb = embed_query(query)
    result = chroma_query(
        query_embedding=q_emb,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    docs = _parse_query_result(result)
    return [(d, float(d.score or 0.0)) for d in docs]


def get_filtered_docs(
    query: str, k: int = 5, threshold: float = SIMILARITY_THRESHOLD
) -> list[KBDocument]:
    """Retrieve up to k chunks, then filter by cosine similarity threshold (FR-03)."""

    scored = similarity_search_with_relevance_scores(query, k=k)
    return [doc for doc, score in scored if score >= threshold]


@dataclass(frozen=True, slots=True)
class Retriever:
    k: int = 5
    score_threshold: float = SIMILARITY_THRESHOLD

    def invoke(self, query: str) -> list[KBDocument]:
        return get_filtered_docs(query, k=self.k, threshold=self.score_threshold)


def get_retriever() -> Retriever:
    # FR-03: minimum cosine similarity threshold of 0.65.
    return Retriever(k=5, score_threshold=SIMILARITY_THRESHOLD)


def get_retriever_with_threshold(threshold: float = SIMILARITY_THRESHOLD) -> Retriever:
    return Retriever(k=5, score_threshold=threshold)
