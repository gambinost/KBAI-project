
# KBAI Final — RAG Assistant (LangChain + Chroma)

This is my final project: a small Retrieval-Augmented Generation (RAG) assistant.

You ask a question, the app retrieves the most relevant chunks from my document set, then the LLM answers **using only those retrieved chunks** and returns the sources (file + page).

## What this project does

- **Ingest** PDFs/DOCX from `assets/` → chunk them → embed them → store vectors in Chroma
- **Retrieve** top-k = 5 chunks for every question with a **minimum cosine similarity threshold of 0.65** (FR-03)
- **Generate** an answer **grounded in the retrieved context** + return citations (source + page)
- **Update the KB**: upload / remove documents without retraining the embedding model

## Tech stack (short)

- FastAPI (API)
- Streamlit (UI)
- LangChain (RAG orchestration)
- ChromaDB (vector store)
- Groq (LLM)
- E5 embeddings (`intfloat/e5-base-v2`) with cosine similarity

## Important config (single source of truth)

All RAG settings are centralized in `src/rag_config.py`:

- Embeddings model: `intfloat/e5-base-v2`
- Vector store path: `data/chromadb_e5`
- Similarity threshold: `0.65`
- Chunking: `512` tokens, overlap `64` tokens

If you see both `data/chromadb` and `data/chromadb_e5`, that’s normal:

- `data/chromadb` is the older index (kept as a backup)
- `data/chromadb_e5` is the **active** one used by the app

## Setup

### 1) Create a `.env`

Add your Groq key:

```
GROQ_API_KEY=your_key_here
```

Optional (API server defaults):

```
HOST=127.0.0.1
PORT=8000
RELOAD=1
LOG_LEVEL=info
```

### 2) Install dependencies (recommended: uv)

```
uv pip install -e . --python .\.venv\Scripts\python.exe
```

## Build / rebuild the vector store

Any time you change documents in `assets/` (or change embeddings/chunking), rebuild the index:

```
.\.venv\Scripts\python.exe scripts\rebuild_index.py
```

Quick sanity check that retrieval scores meet the 0.65 requirement:

```
.\.venv\Scripts\python.exe scripts\eval_retrieval.py
```

## Run the app

### Option A — Streamlit UI

```
streamlit run streamlit_app.py
```

### Option B — API server

I added a simple entry point so you don’t need to type uvicorn flags each time:

```
.\.venv\Scripts\python.exe main.py
```

This starts FastAPI with uvicorn using HOST/PORT/RELOAD from `.env` (defaults: `127.0.0.1:8000`).

## API endpoints (what they do)

### Chat

- `POST /chat`
	- Body: `{ "question": "What is RAG?" }`
	- Returns: `{ answer: str, sources: [{source, page, chunk}] }`

- `POST /chat/stream`
	- Body: `{ "question": "..." }`
	- Streams response chunks (SSE) and finishes with a final payload including sources

### Admin (KB management)

- `POST /admin/upload`
	- Upload a PDF/DOCX (form-data field name: `file`)
	- Saves file to `assets/` and adds its chunks to the vector store

- `DELETE /admin/remove/{source_name}`
	- Removes all chunks for that source name

- `GET /admin/list`
	- Lists all unique sources currently in the vector store

- `GET /admin/chunks?limit=100&offset=0`
	- Returns chunk previews + metadata (useful for debugging/demo)

## Demo checklist (how I show it works)

If I’m demoing to a TA/instructor, this is my simple flow:

1. Run `scripts/eval_retrieval.py` and show that common questions produce a top result with score **≥ 0.65**
2. Ask the same question in Streamlit and show:
	 - the answer
	 - the cited sources/pages
3. Upload a new PDF via `/admin/upload` and show it appears in `/admin/list`
4. Ask a question that should be answered from the new doc and show it gets cited
5. Delete it via `/admin/remove/{source_name}` and show it disappears from `/admin/list`

Using Apidog/Postman is great for showing the raw JSON response, especially the `sources`.

## Notes

- The retriever enforces the **0.65** threshold. If nothing passes, the API/UI returns a “no relevant chunks found” message instead of guessing.
- Every response includes a short disclaimer that it’s based on documentation and may be outdated.
