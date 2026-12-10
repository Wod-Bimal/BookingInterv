from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.models import Base
from app.db.session import get_db
from app.main import create_app
from app.services.embedding import get_embedder
from app.services.vector_store import QdrantVectorStore, get_vector_store


class FakeEmbedder:
    """Returns fixed vectors, so tests need no Gemini key or network."""

    dimensions = 3

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


@pytest.fixture
def client() -> Iterator[TestClient]:
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    testing_session = sessionmaker(bind=engine, expire_on_commit=False)

    store = QdrantVectorStore(QdrantClient(":memory:"), "test", dimensions=3)
    store.ensure_collection()

    def override_db() -> Iterator[Session]:
        with testing_session() as session:
            yield session

    app = create_app()
    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[get_embedder] = lambda: FakeEmbedder()
    app.dependency_overrides[get_vector_store] = lambda: store
    yield TestClient(app)


TEXT = ("This is a test sentence about refunds. " * 30).encode()


def upload(client: TestClient, name: str, data: bytes, **params: object):  # type: ignore[no-untyped-def]
    return client.post(
        "/ingest",
        files={"file": (name, data, "application/octet-stream")},
        params=params,
    )


def test_ingest_txt_and_list_it(client: TestClient) -> None:
    response = upload(client, "policy.txt", TEXT, strategy="fixed", chunk_size=200, chunk_overlap=20)
    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "policy.txt"
    assert body["strategy"] == "fixed"
    assert body["chunk_count"] > 1

    listing = client.get("/documents").json()
    assert [d["id"] for d in listing] == [body["id"]]


def test_unsupported_file_type_returns_415(client: TestClient) -> None:
    assert upload(client, "data.docx", b"hello").status_code == 415


def test_empty_file_returns_422(client: TestClient) -> None:
    assert upload(client, "empty.txt", b"   ").status_code == 422


def test_overlap_not_smaller_than_size_returns_422(client: TestClient) -> None:
    response = upload(client, "a.txt", TEXT, chunk_size=100, chunk_overlap=100)
    assert response.status_code == 422


def test_unknown_strategy_returns_422(client: TestClient) -> None:
    assert upload(client, "a.txt", TEXT, strategy="magic").status_code == 422