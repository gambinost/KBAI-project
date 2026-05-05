from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from src.models.request_schema import QueryRequest
from src.chain import (
    rag_chain,
    get_retriever,
    format_sources,
    format_docs,
    prompt_template,
    llm,
    DISCLAIMER,
)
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
        messages = prompt_template.format_messages(context=context, question=question)

        full_answer = ""
        for chunk in llm.stream(messages):
            if chunk.content:
                full_answer += chunk.content
                yield f"data: {json.dumps({'chunk': chunk.content})}\n\n"

        full_answer += DISCLAIMER
        sources = format_sources(docs)

        yield f"data: {json.dumps({'done': True, 'answer': full_answer, 'sources': [{'source': s.source, 'page': s.page, 'chunk': s.chunk} for s in sources]})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
