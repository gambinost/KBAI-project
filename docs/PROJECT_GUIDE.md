# Project Guide (Team + Demo)

This repo implements a Retrieval-Augmented Generation (RAG) assistant:
- **Ingest** PDFs/DOCX into a vector database (ChromaDB)
- **Retrieve** top-k chunks with a similarity threshold
- **Generate** an answer using only retrieved context (grounded)
- **Cite** sources (file + page)

## How to run

### 1) Configure environment
Create `.env` at repo root:
```env
GROQ_API_KEY=your_key_here
HOST=127.0.0.1
PORT=8000
RELOAD=1
```

### 2) Install deps
This project uses `uv`.
```bash
uv pip install -e .
```

### 3) Build / rebuild the vector DB
Ingest everything in `assets/`:
```bash
uv run python -m src.ingest
```

### 4) Run API
```bash
uv run python main.py
```
Then open Swagger UI: `http://127.0.0.1:8000/docs`

### 5) Run Streamlit UI
In a separate terminal:
```bash
uv run streamlit run streamlit_app.py
```

## Demo script (what to show)

### A) Prove retrieval + grounding
1) Ask a question in Streamlit (Chat tab)
2) Expand “Retrieved chunks”
3) Show that the answer content is supported by the retrieved chunks + sources

### B) Prove KB update works (add/remove)
Use Swagger UI (`/docs`) or curl.

**Add**
- `POST /admin/upload` (form-data `file=@...`)
- Confirm `GET /admin/list` includes the new doc

**Remove**
- `DELETE /admin/remove/{source_name}`
- Confirm `GET /admin/list` no longer includes it

**Optional stronger proof**
- `GET /admin/chunks?limit=5000&offset=0` and search for the filename

## Data / caching notes (so demos are smooth)

- Streamlit caches vector DB reads. If you add/remove a doc and Streamlit doesn’t update instantly, refresh the page or clear the chat / rerun.
- Deleting a doc via API removes chunks from the vector DB but does not delete the file from `assets/`. If you re-run ingestion later, that file can be re-ingested unless you also remove it from `assets/`.

## Branch comparison: `main` vs `old-way`

This repo intentionally has two approaches.

### `main` branch (LangChain-based)
- Uses LangChain for orchestration and Groq integration.
- Key dependency differences (examples): `langchain`, `langchain-groq`, `langchain-chroma`.
- RAG chain is a LangChain `Runnable` (prompt templating + LLM calls handled by LangChain).

### `old-way` branch (no framework / direct clients)
- No LangChain or LangGraph.
- Uses the Groq SDK directly via `client.chat.completions.create(...)`.
- Uses ChromaDB directly via `chromadb` client helpers.
- Prompt is built manually and context is injected into the system prompt.

### Why keep both?
- `main`: demonstrates a framework-based orchestration.
- `old-way`: demonstrates understanding of the underlying RAG mechanics without abstractions.

## Where the main logic lives

- `src/ingest.py`: loads PDFs/DOCX, chunks, embeds, writes to Chroma
- `src/retriever.py`: raw similarity search + threshold filtering
- `src/chain.py`: builds prompts + calls Groq + formats sources
- `src/routes/chat.py`: chat endpoints (non-stream + SSE)
- `src/routes/admin.py`: upload/remove/list/chunks endpoints
- `streamlit_app.py`: UI + retrieval visualizations

## API reference
See `docs/API.md` for every endpoint + copy/paste requests.
