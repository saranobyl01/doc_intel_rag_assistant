import pytest

from app.core.config import get_llm, get_settings
from app.core.dependencies import (
    get_embedder,
    get_index_jobs,
    get_vector_store,
)
from app.main import app
from app.services.index_jobs import IndexJobs
from app.services.vector_store import VectorStore
from tests.fakes import FakeEmbedder, FakeLLM


@pytest.fixture(autouse=True)
def isolated_app(tmp_path, monkeypatch):
    """Every test gets a temp data folder, fake AI services and fixed settings."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv(
        "RAG_MIN_SCORE", "0.2"
    )  # fake embeddings score lower than real ones
    get_settings.cache_clear()
    embedder, vectors, jobs = (
        FakeEmbedder(),
        VectorStore(tmp_path / "chroma", "fake"),
        IndexJobs(),
    )
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_vector_store] = lambda: vectors
    app.dependency_overrides[get_index_jobs] = lambda: jobs
    app.dependency_overrides[get_llm] = lambda: FakeLLM()
    yield
    app.dependency_overrides.clear()
    get_settings.cache_clear()
