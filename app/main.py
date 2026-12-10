from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import bookings, chat, health, ingestion
from app.api.middleware import request_logging
from app.core.config import get_settings
from app.core.logging_config import setup_logging
from app.db.session import init_db
from app.services.vector_store import get_vector_store


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Runs once at startup: create tables and the Qdrant collection."""
    init_db()
    get_vector_store().ensure_collection()
    yield


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    setup_logging(get_settings().log_level)

    app = FastAPI(
        title="RAG Backend",
        description="Document ingestion and conversational RAG with interview booking.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.middleware("http")(request_logging)

    for router in (health.router, ingestion.router, chat.router, bookings.router):
        app.include_router(router)
    return app


app = create_app()




# from collections.abc import AsyncIterator
# from contextlib import asynccontextmanager

# from fastapi import FastAPI

# from app.api import bookings, chat, ingestion
# from app.core.config import get_settings
# from app.db.session import init_db
# from app.services.vector_store import get_vector_store


# @asynccontextmanager
# async def lifespan(_: FastAPI) -> AsyncIterator[None]:
#     """Runs once at startup: create tables and the Qdrant collection."""
#     init_db()
#     get_vector_store().ensure_collection()
#     yield


# def create_app() -> FastAPI:
#     """Build and configure the FastAPI application."""
#     app = FastAPI(
#         title="RAG Backend",
#         description="Document ingestion and conversational RAG with interview booking.",
#         version="0.1.0",
#         lifespan=lifespan,
#     )

#     @app.get("/health", tags=["system"])
#     def health() -> dict[str, str]:
#         settings = get_settings()
#         return {"status": "ok", "qdrant_url": settings.qdrant_url}

#     app.include_router(ingestion.router)
#     app.include_router(chat.router)
#     app.include_router(bookings.router)
#     return app

    


# app = create_app()