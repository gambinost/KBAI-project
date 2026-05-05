from __future__ import annotations

import os
from typing import Iterator

from dotenv import load_dotenv
from groq import Groq

from src.kb_document import KBDocument
from src.models.response_schema import RAGResponse, Source
from src.retriever import get_retriever


load_dotenv()


MODEL_NAME = "llama-3.3-70b-versatile"
TEMPERATURE = 0.3


DISCLAIMER = (
    "\n\nDISCLAIMER: This assistant answers only from retrieved knowledge-base documents. "
    "It may be incomplete or incorrect and is not professional advice."
)


SYSTEM_INSTRUCTIONS = (
    "You are a helpful assistant. You must answer using ONLY the provided CONTEXT. "
    "If the CONTEXT does not contain the answer, say you don't have enough information in the knowledge base. "
    "Do not use outside knowledge."
)


def _get_client() -> Groq:
    return Groq()


def _llm_not_configured_message() -> str:
    return (
        "The LLM is not configured. Please set GROQ_API_KEY in your environment or .env file "
        "and restart the server."
    )


def format_docs(docs: list[KBDocument]) -> str:
    return "\n\n".join(d.page_content for d in docs if d.page_content)


def format_sources(docs: list[KBDocument]) -> list[Source]:
    out: list[Source] = []
    for doc in docs:
        text = doc.page_content or ""
        src = str((doc.metadata or {}).get("source", "unknown")).replace("\\", "/")
        out.append(
            Source(
                source=src,
                page=str((doc.metadata or {}).get("page", "unknown")),
                chunk=(text[:200] + "...") if len(text) > 200 else text,
            )
        )
    return out


def build_messages(*, context: str, question: str) -> list[dict[str, str]]:
    system = (
        f"{SYSTEM_INSTRUCTIONS}\n\nCONTEXT:\n{context}"
        if context
        else SYSTEM_INSTRUCTIONS
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]


def llm_complete(messages: list[dict[str, str]]) -> str:
    if not os.getenv("GROQ_API_KEY"):
        return _llm_not_configured_message()

    client = _get_client()
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            messages=messages,
        )
        # OpenAI-compatible response shape.
        content = getattr(resp.choices[0].message, "content", "")
        return content or ""
    except Exception:
        return (
            "The LLM request failed. Please verify GROQ_API_KEY and model availability."
        )


def llm_stream(messages: list[dict[str, str]]) -> Iterator[str]:
    if not os.getenv("GROQ_API_KEY"):
        yield _llm_not_configured_message()
        return

    client = _get_client()
    try:
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            messages=messages,
            stream=True,
        )
        for event in stream:
            try:
                delta = event.choices[0].delta
                piece = getattr(delta, "content", None)
            except Exception:
                piece = None
            if piece:
                yield piece
    except Exception:
        yield "The LLM request failed. Please verify GROQ_API_KEY and model availability."


class RAGChain:
    def invoke(self, input: dict) -> RAGResponse:
        question = input["question"]
        docs = get_retriever().invoke(question)
        if not docs:
            answer = (
                "I couldn't find any knowledge-base chunks that meet the minimum cosine similarity threshold "
                "for this question. Please rephrase the question or add more relevant documents."
                + DISCLAIMER
            )
            return {"answer": answer, "sources": []}

        context = format_docs(docs)
        messages = build_messages(context=context, question=question)
        answer = llm_complete(messages) + DISCLAIMER
        return {"answer": answer, "sources": format_sources(docs)}

    def stream(self, input: dict) -> Iterator[str]:
        question = input["question"]
        docs = get_retriever().invoke(question)
        if not docs:
            yield (
                "I couldn't find any knowledge-base chunks that meet the minimum cosine similarity threshold "
                "for this question. Please rephrase the question or add more relevant documents."
            )
            yield DISCLAIMER
            return

        context = format_docs(docs)
        messages = build_messages(context=context, question=question)
        for piece in llm_stream(messages):
            yield piece
        yield DISCLAIMER


rag_chain = RAGChain()
