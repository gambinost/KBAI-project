from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from src.models.request_schema import QueryRequest
from src.chain import (
    DISCLAIMER,
    build_messages,
    format_docs,
    format_sources,
    llm_stream,
    rag_chain,
)
from src.retriever import get_retriever
import json

router = APIRouter()


@router.post("/")
async def ask(request: QueryRequest):
    result = rag_chain.invoke({"question": request.question})
    return {
        "answer": result["answer"],
        "sources": [
            {"source": s.source, "page": s.page, "chunk": s.chunk}
            for s in result["sources"]
        ],
    }


@router.post("/stream")
async def ask_stream(request: QueryRequest):
    async def event_stream():
        question = request.question
        retriever = get_retriever()

        docs = retriever.invoke(question)

        if not docs:
            full_answer = (
                "I couldn't find any knowledge-base chunks that meet the minimum "
                "cosine similarity threshold for this question. Please rephrase "
                "the question or add more relevant documents to the knowledge base."
                + DISCLAIMER
            )
            yield (
                "data: "
                + json.dumps(
                    {
                        "done": True,
                        "answer": full_answer,
                        "sources": [],
                    }
                )
                + "\n\n"
            )
            return
        context = format_docs(docs)
        messages = build_messages(context=context, question=question)

        full_answer = ""
        for piece in llm_stream(messages):
            full_answer += piece
            yield f"data: {json.dumps({'chunk': piece})}\n\n"

        full_answer += DISCLAIMER
        sources = format_sources(docs)

        yield f"data: {json.dumps({'done': True, 'answer': full_answer, 'sources': [{'source': s.source, 'page': s.page, 'chunk': s.chunk} for s in sources]})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
