from typing import TypedDict, NamedTuple


class Source(NamedTuple):
    source: str
    page: str
    chunk: str


class RAGResponse(TypedDict):
    answer: str
    sources: list[Source]
