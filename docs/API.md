# API Endpoints (FastAPI)

Base URL (default): `http://127.0.0.1:8000`

OpenAPI / Swagger UI: `http://127.0.0.1:8000/docs`

## Chat

### POST `/chat`
Ask a question (non-streaming).

**Request body (JSON)**
```json
{
  "question": "What is RAG?"
}
```

**Response (JSON)**
```json
{
  "answer": "...",
  "sources": [
    { "source": "some.pdf", "page": "3", "chunk": "..." }
  ]
}
```

**curl**
```bash
curl -X POST "http://127.0.0.1:8000/chat" \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is RAG?\"}"
```

### POST `/chat/stream`
Ask a question (streaming via Server-Sent Events).

**Request body (JSON)**
```json
{
  "question": "Explain prompt templates"
}
```

**Response (SSE)**
- Streams events of the form `data: {"chunk": "..."}`
- Finishes with a final event `data: {"done": true, "answer": "...", "sources": [...]}`

**curl (prints SSE stream)**
```bash
curl -N -X POST "http://127.0.0.1:8000/chat/stream" \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"Explain prompt templates\"}"
```

## Admin (Knowledge Base Management)

These endpoints manage the knowledge base without retraining the embedding model.

### POST `/admin/upload`
Upload a PDF or DOCX and immediately ingest it into the vector store.

**Request**
- `multipart/form-data`
- Field name: `file`

**curl (PDF)**
```bash
curl -X POST "http://127.0.0.1:8000/admin/upload" \
  -F "file=@assets/LangGraph.pdf"
```

**curl (DOCX)**
```bash
curl -X POST "http://127.0.0.1:8000/admin/upload" \
  -F "file=@assets/some.docx"
```

**Response (JSON)**
```json
{
  "status": "success",
  "message": "LangGraph.pdf uploaded successfully",
  "filename": "LangGraph.pdf",
  "chunks": 123
}
```

### DELETE `/admin/remove/{source_name}`
Delete ALL chunks from the vector DB whose metadata `source` matches `{source_name}`.

**Important**
- This deletes from the *vector store*.
- It does **not** delete the physical file from `assets/`.

**curl**
```bash
curl -X DELETE "http://127.0.0.1:8000/admin/remove/LangGraph.pdf"
```

**How to verify deletion live (demo-friendly)**
1) Before delete: `GET /admin/list` shows the document
2) Delete it
3) After delete: `GET /admin/list` no longer shows it

Optional stronger check:
```bash
curl "http://127.0.0.1:8000/admin/chunks?limit=5000&offset=0" | findstr /i "LangGraph.pdf"
```
If `findstr` prints nothing after deletion, no remaining chunks reference that doc.

### GET `/admin/list`
List unique document sources currently present in the vector DB.

**curl**
```bash
curl "http://127.0.0.1:8000/admin/list"
```

**Response (JSON)**
```json
{
  "status": "success",
  "documents": ["A.pdf", "B.pdf"],
  "count": 2
}
```

### GET `/admin/chunks?limit=100&offset=0`
Debug endpoint: preview chunks and metadata.

**Query params**
- `limit` (default 100)
- `offset` (default 0)

**curl**
```bash
curl "http://127.0.0.1:8000/admin/chunks?limit=50&offset=0"
```

**Response (JSON)**
```json
{
  "status": "success",
  "chunks": [
    {"id": "...", "text": "...", "source": "A.pdf", "page": 1}
  ],
  "total": 1234,
  "showing": 50
}
```
