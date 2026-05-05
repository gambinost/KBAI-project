from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class KBDocument:
    """Minimal document container (LangChain-free).

    Matches the attributes our RAG pipeline needs:
    - `page_content` for prompt context
    - `metadata` for citations (`source`, `page`, etc.)
    - optional `score` for UI/debug
    """

    page_content: str
    metadata: dict[str, Any]
    score: float | None = None
