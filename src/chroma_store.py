from __future__ import annotations

from functools import lru_cache
import os
from typing import Any

import chromadb

from src.rag_config import VECTORSTORE_PATH


DEFAULT_COLLECTION_NAME = "kbai"


@lru_cache(maxsize=1)
def get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=VECTORSTORE_PATH)


def _first_collection_name() -> str | None:
    client = get_client()
    cols = client.list_collections()
    if not cols:
        return None
    # Chroma returns Collection objects with a `.name` attribute.
    return cols[0].name


@lru_cache(maxsize=4)
def get_collection(name: str | None = None):
    """Get an existing collection if present, otherwise create one.

    We try hard to open whatever collection already exists in the persisted DB
    (e.g., if it was created by another tool), so the old-way branch can read
    previously indexed data.
    """

    client = get_client()

    resolved_name = name or _first_collection_name() or DEFAULT_COLLECTION_NAME

    try:
        return client.get_collection(resolved_name)
    except Exception:
        # Create with cosine space for consistent distance semantics.
        return client.get_or_create_collection(
            name=resolved_name, metadata={"hnsw:space": "cosine"}
        )


def add_documents(
    *,
    documents: list[str],
    metadatas: list[dict[str, Any]],
    ids: list[str],
    embeddings: list[list[float]],
    collection_name: str | None = None,
) -> None:
    collection = get_collection(collection_name)
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids,
        embeddings=embeddings,
    )


def query(
    *,
    query_embedding: list[float],
    n_results: int,
    include: list[str],
    where: dict[str, Any] | None = None,
    collection_name: str | None = None,
) -> dict[str, Any]:
    collection = get_collection(collection_name)
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=include,
        where=where,
    )


def get_all(
    *,
    include: list[str],
    collection_name: str | None = None,
) -> dict[str, Any]:
    collection = get_collection(collection_name)
    return collection.get(include=include)


def delete_by_source(source_name: str, collection_name: str | None = None) -> bool:
    """Delete all chunks belonging to a given source.

    Returns:
        True if at least one chunk was deleted, False otherwise.

    Notes:
        We intentionally do not rely on `where={"source": ...}` alone because
        stored metadata may contain different path styles (e.g., `assets\\x.pdf`
        vs `x.pdf`).
    """

    collection = get_collection(collection_name)

    def _norm(s: object) -> str:
        return str(s).replace("\\", "/")

    target = _norm(source_name)
    target_base = os.path.basename(target)

    snapshot = collection.get(include=["metadatas"])
    ids: list[str] = list((snapshot or {}).get("ids") or [])
    metas: list[dict[str, Any] | None] = list((snapshot or {}).get("metadatas") or [])

    ids_to_delete: list[str] = []
    for doc_id, meta in zip(ids, metas):
        src = _norm((meta or {}).get("source", ""))
        src_base = os.path.basename(src)
        if src == target or src.endswith("/" + target) or src_base == target_base:
            ids_to_delete.append(doc_id)

    if not ids_to_delete:
        return False

    collection.delete(ids=ids_to_delete)
    return True
