"""Central configuration for the RAG pipeline.

Keep these values consistent across ingestion, retrieval, API, and Streamlit.
"""

# Free, retrieval-tuned embedding model.
# E5 requires prefixing queries as "query: ..." and passages as "passage: ...".
EMBEDDINGS_MODEL = "intfloat/e5-base-v2"

# Persist vector DB here. Use a fresh path when changing embedding model/chunking.
VECTORSTORE_PATH = "data/chromadb_e5"

# README FR-03 requirement.
SIMILARITY_THRESHOLD = 0.65

# README chunking requirement (tokens, not characters).
CHUNK_SIZE_TOKENS = 512
CHUNK_OVERLAP_TOKENS = 64
