from langchain_chroma import Chroma

from src.embeddings import get_embeddings
from src.rag_config import SIMILARITY_THRESHOLD, VECTORSTORE_PATH


def get_vectorstore():
    return Chroma(
        persist_directory=VECTORSTORE_PATH,
        embedding_function=get_embeddings(),
    )


def get_retriever():
    # FR-03: minimum cosine similarity threshold of 0.65.
    return get_retriever_with_threshold(SIMILARITY_THRESHOLD)


def get_retriever_with_threshold(threshold: float = SIMILARITY_THRESHOLD):
    return get_vectorstore().as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": 5, "score_threshold": threshold},
    )


def get_filtered_docs(query: str, k: int = 5, threshold: float = SIMILARITY_THRESHOLD):
    """Retrieve docs with relevance scores and filter by threshold.

    Uses similarity_search_with_relevance_scores which returns a similarity-like
    value in [0,1]. For cosine space, this behaves like cosine similarity.
    Returns docs with relevance >= threshold (FR-03).
    """
    vectorstore = get_vectorstore()
    docs_with_scores = vectorstore.similarity_search_with_relevance_scores(query, k=k)
    filtered_docs = [doc for doc, score in docs_with_scores if score >= threshold]
    return filtered_docs
