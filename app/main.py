from fastapi import FastAPI

from app.core.config import get_settings


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="RAG Backend",
        description="Document ingestion and conversational RAG with interview booking.",
        version="0.1.0",
    )

    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        settings = get_settings()
        return {"status": "ok", "qdrant_url": settings.qdrant_url}

    return app


app = create_app()