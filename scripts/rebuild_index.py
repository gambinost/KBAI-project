from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ingest import build_vectorstore, chunk_documents, load_documents
from src.rag_config import EMBEDDINGS_MODEL, VECTORSTORE_PATH


def main() -> None:
    path = Path(VECTORSTORE_PATH)
    print("Rebuilding vector store...")
    print(f"- embedding model: {EMBEDDINGS_MODEL}")
    print(f"- persist dir:     {path}")

    if path.exists():
        print("- removing existing persist directory")
        shutil.rmtree(path)

    docs = load_documents()
    chunks = chunk_documents(docs)
    build_vectorstore(chunks)

    print(f"Done. {len(chunks)} chunks indexed.")


if __name__ == "__main__":
    main()
