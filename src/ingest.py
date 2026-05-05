from __future__ import annotations

import os
import uuid
from typing import Iterable

import docx2txt
from pypdf import PdfReader
from transformers import AutoTokenizer

from src.chroma_store import add_documents as chroma_add_documents
from src.chroma_store import delete_by_source as chroma_delete_by_source
from src.chroma_store import get_all as chroma_get_all
from src.embeddings import embed_passages
from src.kb_document import KBDocument
from src.rag_config import CHUNK_OVERLAP_TOKENS, CHUNK_SIZE_TOKENS, EMBEDDINGS_MODEL


ASSETS_DIR = "assets"


def _token_chunk(
    text: str, tokenizer, chunk_size: int, chunk_overlap: int
) -> Iterable[str]:
    tokens = tokenizer.encode(text or "", add_special_tokens=False)
    if not tokens:
        return

    step = max(1, chunk_size - chunk_overlap)
    for start in range(0, len(tokens), step):
        chunk_tokens = tokens[start : start + chunk_size]
        chunk_text = tokenizer.decode(chunk_tokens).strip()
        if chunk_text:
            yield chunk_text


def _load_pdf_pages(file_path: str) -> list[KBDocument]:
    reader = PdfReader(file_path)
    source_name = os.path.basename(file_path)
    docs: list[KBDocument] = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        docs.append(
            KBDocument(
                page_content=text,
                metadata={"source": source_name, "page": i + 1},
            )
        )
    return docs


def _load_docx(file_path: str) -> list[KBDocument]:
    source_name = os.path.basename(file_path)
    text = docx2txt.process(file_path) or ""
    return [
        KBDocument(page_content=text, metadata={"source": source_name, "page": "N/A"})
    ]


def load_documents(assets_dir: str = ASSETS_DIR) -> list[KBDocument]:
    docs: list[KBDocument] = []
    if not os.path.isdir(assets_dir):
        return docs
    for file in os.listdir(assets_dir):
        file_path = os.path.join(assets_dir, file)
        if file.lower().endswith(".pdf"):
            docs.extend(_load_pdf_pages(file_path))
        elif file.lower().endswith(".docx"):
            docs.extend(_load_docx(file_path))
    return docs


def chunk_documents(docs: list[KBDocument]) -> list[KBDocument]:
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDINGS_MODEL)
    # We tokenize full pages/documents then slice into smaller chunks; disable warnings
    # tied to the model's max length during this preprocessing step.
    tokenizer.model_max_length = int(1e9)

    chunks: list[KBDocument] = []
    for doc in docs:
        for idx, chunk_text in enumerate(
            _token_chunk(
                doc.page_content,
                tokenizer,
                chunk_size=CHUNK_SIZE_TOKENS,
                chunk_overlap=CHUNK_OVERLAP_TOKENS,
            )
        ):
            meta = dict(doc.metadata)
            meta["chunk_index"] = idx
            chunks.append(KBDocument(page_content=chunk_text, metadata=meta))
    return chunks


def build_vectorstore(chunks: list[KBDocument]) -> int:
    """Add chunks to the persisted Chroma collection. Returns number of chunks written."""

    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]
    embeddings = embed_passages(texts)
    ids = [str(uuid.uuid4()) for _ in chunks]

    chroma_add_documents(
        documents=texts,
        metadatas=metadatas,
        ids=ids,
        embeddings=embeddings,
    )
    return len(chunks)


def add_documents(file_path: str) -> int:
    """Add a document to the vector store. Returns number of chunks added."""

    if file_path.lower().endswith(".pdf"):
        docs = _load_pdf_pages(file_path)
    elif file_path.lower().endswith(".docx"):
        docs = _load_docx(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")

    chunks = chunk_documents(docs)
    return build_vectorstore(chunks)


def remove_document(source_name: str) -> bool:
    """Remove all chunks with metadata.source == source_name."""

    return chroma_delete_by_source(source_name)


def list_documents() -> list[str]:
    """List unique document sources in the vector store."""

    docs = chroma_get_all(include=["metadatas"])
    sources = set()
    for m in docs.get("metadatas") or []:
        if m is None:
            continue
        src = str((m or {}).get("source", "unknown")).replace("\\", "/")
        # Collapse variants like "assets/foo.pdf" vs "foo.pdf" vs absolute paths.
        sources.add(os.path.basename(src))
    return sorted(sources)


if __name__ == "__main__":
    docs = load_documents()
    chunks = chunk_documents(docs)
    n = build_vectorstore(chunks)
    print(f"Done. {n} chunks indexed.")
