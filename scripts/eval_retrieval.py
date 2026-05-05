from __future__ import annotations

from collections.abc import Iterable
import sys
from pathlib import Path
from src.rag_config import SIMILARITY_THRESHOLD
from src.retriever import get_vectorstore

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_QUERIES: list[str] = [
    "What is RAG?",
    "What is a retriever in LangChain?",
    "What is ChromaDB used for?",
    "What is a vector store?",
    "How does similarity search work?",
]


def _print_results(title: str, rows: Iterable[tuple[str, float]]) -> None:
    print(title)
    for i, (label, score) in enumerate(rows, start=1):
        print(f"  {i:>2}. {score:.4f} | {label}")


def main(queries: list[str] = DEFAULT_QUERIES) -> None:
    vs = get_vectorstore()

    pass_count = 0
    for q in queries:
        print("\n" + "=" * 80)
        print(f"Query: {q}")

        rel = vs.similarity_search_with_relevance_scores(q, k=5)
        rel_rows = [
            (
                f"{d.metadata.get('source', 'unknown')} p.{d.metadata.get('page', 'N/A')}",
                float(s),
            )
            for d, s in rel
        ]
        _print_results(
            "relevance (>= is better; behaves like cosine similarity)", rel_rows
        )

        best = max((s for _, s in rel_rows), default=0.0)
        if best >= SIMILARITY_THRESHOLD:
            pass_count += 1

        dist = vs.similarity_search_with_score(q, k=5)
        dist_rows = [
            (
                f"{d.metadata.get('source', 'unknown')} p.{d.metadata.get('page', 'N/A')}",
                float(s),
            )
            for d, s in dist
        ]
        _print_results(
            "distance (<= is better; for cosine typically 1 - similarity)", dist_rows
        )

        print(f"Best relevance: {best:.4f} (threshold {SIMILARITY_THRESHOLD})")

    print("\n" + "=" * 80)
    print(f"Queries with >=1 hit above threshold: {pass_count}/{len(queries)}")


if __name__ == "__main__":
    main()
