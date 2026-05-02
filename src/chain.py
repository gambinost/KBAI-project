from typing import TypedDict, NamedTuple, Iterator
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig
from langchain import ChatGroq
from src.retriever import get_retriever


class Source(NamedTuple):
    source: str
    page: str
    chunk: str


class RAGResponse(TypedDict):
    answer: str
    sources: list[Source]


llm = ChatGroq(model="qwen/qwen3-32b", temperature=0.3)

DISCLAIMER = (
    "\n\n---\nThis information is based on LangChain documentation. "
    "Things could be outdated. Visit langchain.com for the most up-to-date information."
)

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:

{context}

Question: {question}

Provide a detailed answer:"""
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def format_sources(docs) -> list[Source]:
    return [
        Source(
            source=doc.metadata.get("source", "unknown"),
            page=str(doc.metadata.get("page", "unknown")),
            chunk=doc.page_content[:200] + "..."
            if len(doc.page_content) > 200
            else doc.page_content,
        )
        for doc in docs
    ]


class RAGChain(Runnable):
    def __init__(self, llm, prompt_template):
        self.llm = llm
        self.prompt_template = prompt_template

    def _get_retriever(self):
        return get_retriever()

    def invoke(
        self, input: dict, config: RunnableConfig | None = None, **kwargs
    ) -> RAGResponse:
        question = input["question"]
        retriever = self._get_retriever()

        docs = retriever.invoke(question)

        context = format_docs(docs)
        messages = self.prompt_template.format_messages(
            context=context, question=question
        )
        answer = self.llm.invoke(messages).content + DISCLAIMER

        sources = format_sources(docs)

        return {"answer": answer, "sources": sources}

    def stream(
        self, input: dict, config: RunnableConfig | None = None
    ) -> Iterator[str]:
        question = input["question"]
        retriever = self._get_retriever()

        docs = retriever.invoke(question)

        context = format_docs(docs)
        messages = self.prompt_template.format_messages(
            context=context, question=question
        )

        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield chunk.content

        yield DISCLAIMER


rag_chain = RAGChain(llm, prompt_template)
