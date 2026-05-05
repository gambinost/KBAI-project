from fastapi import FastAPI
from src.routes import chat, admin

app = FastAPI(title="LangChain RAG Assistant")

app.include_router(chat.router, prefix="/chat", tags=["Chat"])
app.include_router(admin.router, prefix="/admin", tags=["Admin"])


def run() -> None:
    """Run the API server.

    Allows launching with `python main.py` instead of typing the full uvicorn command.
    Configure with env vars (or a .env file): HOST, PORT, RELOAD.
    """

    import os

    import uvicorn
    from dotenv import load_dotenv

    load_dotenv()

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    reload = os.getenv("RELOAD", "1").strip().lower() not in {"0", "false", "no"}

    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=reload,
        log_level=os.getenv("LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    run()
