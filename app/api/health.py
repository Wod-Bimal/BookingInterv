"""Liveness and readiness endpoints."""

import logging
from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, Response, status
from redis import Redis
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services.memory import get_redis
from app.services.vector_store import VectorStore, get_vector_store

logger = logging.getLogger(__name__)

router = APIRouter(tags=["system"])


def _check(name: str, probe: Callable[[], object]) -> str:
    try:
        probe()
    except Exception:  # any failure means "not ready"; details go to the log
        logger.warning("Readiness check failed: %s", name, exc_info=True)
        return "unavailable"
    return "ok"


@router.get("/health", summary="Is the process alive?")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready", summary="Can the app reach its dependencies?")
def ready(
    response: Response,
    db: Annotated[Session, Depends(get_db)],
    redis: Annotated[Redis, Depends(get_redis)],
    store: Annotated[VectorStore, Depends(get_vector_store)],
) -> dict[str, str]:
    checks = {
        "database": _check("database", lambda: db.execute(text("SELECT 1"))),
        "redis": _check("redis", redis.ping),
        "qdrant": _check("qdrant", store.ping),
    }
    healthy = all(value == "ok" for value in checks.values())
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ok" if healthy else "degraded", **checks}