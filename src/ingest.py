from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
import os
from typing import List
from langchain_core.documents import Document
from transformers import AutoTokenizer

from src.embeddings import get_embeddings as build_embeddings
from src.rag_config import (
    CHUNK_OVERLAP_TOKENS,
    CHUNK_SIZE_TOKENS,
    EMBEDDINGS_MODEL,
    VECTORSTORE_PATH,
)

ASSETS_DIR = "assets"


def get_embeddings():
    return build_embeddings()


def load_documents(assets_dir: str = ASSETS_DIR) -> List[Document]:
    docs = []
    for file in os.listdir(assets_dir):
        file_path = os.path.join(assets_dir, file)
        if file.endswith(".pdf"):
            loader = PyPDFLoader(file_path)
            docs.extend(loader.load())
        elif file.endswith(".docx"):
            loader = Docx2txtLoader(file_path)
            docs.extend(loader.load())
    return docs


def chunk_documents(docs: List[Document]):
    # IMPORTANT: README requires 512 *tokens* with 64-token overlap.
    # RecursiveCharacterTextSplitter defaults to characters, so we must provide a tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDINGS_MODEL)
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=CHUNK_SIZE_TOKENS,
        chunk_overlap=CHUNK_OVERLAP_TOKENS,
    )
    return splitter.split_documents(docs)


def build_vectorstore(chunks: List[Document]):
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=VECTORSTORE_PATH,
        collection_metadata={"hnsw:space": "cosine"},
    )
    return vectorstore


def load_vectorstore():
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=VECTORSTORE_PATH,
        embedding_function=embeddings,
    )


def add_documents(file_path: str) -> int:
    """Add a document to the vector store. Returns number of chunks added."""
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith(".docx"):
        loader = Docx2txtLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")

    docs = loader.load()
    chunks = chunk_documents(docs)

    vectorstore = load_vectorstore()
    vectorstore.add_documents(chunks)

    return len(chunks)


def remove_document(source_name: str) -> bool:
    """Remove a document from vector store by source name. Returns True if found and removed."""
    vectorstore = load_vectorstore()

    docs = vectorstore.get(where={"source": source_name})
    if not docs or not docs.get("ids"):
        return False

    ids_to_remove = docs["ids"]
    vectorstore.delete(ids=ids_to_remove)
    return True


def list_documents() -> List[str]:
    """List all document sources in the vector store."""
    vectorstore = load_vectorstore()
    docs = vectorstore.get()
    sources = set(
        doc.get("source", "unknown") for doc in docs.get("metadatas", []) if doc
    )
    return sorted(list(sources))


if __name__ == "__main__":
    docs = load_documents()
    chunks = chunk_documents(docs)
    build_vectorstore(chunks)
    print(f"Done. {len(chunks)} chunks indexed.")
