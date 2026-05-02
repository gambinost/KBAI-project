from fastapi import FastAPI
from src.routes import chat, admin

app = FastAPI(title="LangChain RAG Assistant")

app.include_router(chat.router, prefix="/chat", tags=["Chat"])
app.include_router(admin.router, prefix="/admin", tags=["Admin"])
