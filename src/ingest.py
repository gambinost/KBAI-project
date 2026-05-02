from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os
from typing import List
from langchain_core.documents import Document

EMBEDDINGS_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTORSTORE_PATH = "data/vectorstore"
ASSETS_DIR = "assets"


def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL)


def load_documents(assets_dir: str = ASSETS_DIR) -> List[Document]:
    docs = []
    for file in os.listdir(assets_dir):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(assets_dir, file))
            docs.extend(loader.load())
    return docs


def chunk_documents(docs: List[Document]):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=64,
    )
    return splitter.split_documents(docs)


def build_vectorstore(chunks: List[Document]):
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(VECTORSTORE_PATH)
    return vectorstore


def load_vectorstore():
    embeddings = get_embeddings()
    return FAISS.load_local(
        VECTORSTORE_PATH, embeddings, allow_dangerous_deserialization=True
    )


def add_documents(file_path: str) -> int:
    """Add a PDF to the vector store. Returns number of chunks added."""
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    chunks = chunk_documents(docs)

    vectorstore = load_vectorstore()
    vectorstore.add_documents(chunks)
    vectorstore.save_local(VECTORSTORE_PATH)

    return len(chunks)


def remove_document(source_name: str) -> bool:
    """Remove a document from vector store by source name. Returns True if found and removed."""
    vectorstore = load_vectorstore()

    docs = vectorstore.similarity_search("", k=1000)
    to_remove = [doc for doc in docs if doc.metadata.get("source") == source_name]

    if not to_remove:
        return False

    ids_to_remove = [
        doc.metadata.get("source") for doc in to_remove if doc.metadata.get("source")
    ]
    if ids_to_remove:
        vectorstore.delete(ids_to_remove)
        vectorstore.save_local(VECTORSTORE_PATH)
        return True

    return False


def list_documents() -> List[str]:
    """List all document sources in the vector store."""
    vectorstore = load_vectorstore()
    docs = vectorstore.similarity_search("", k=1000)
    sources = set(doc.metadata.get("source", "unknown") for doc in docs)
    return sorted(list(sources))


if __name__ == "__main__":
    docs = load_documents()
    chunks = chunk_documents(docs)
    build_vectorstore(chunks)
    print(f"Done. {len(chunks)} chunks indexed.")
