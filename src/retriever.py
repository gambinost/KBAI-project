from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def get_retriever():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.load_local(
        "data/vectorstore", embeddings, allow_dangerous_deserialization=True
    )
    return vectorstore.as_retriever(
        kwargs={"search_kwargs": {"k": 5}, "temperature": 0.65}
    )
