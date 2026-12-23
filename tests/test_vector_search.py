import math
import re
import zlib

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.dependencies import get_embedder, get_vector_store
from app.main import app
from app.models.documents import ExtractedDocument, TextBlock
from app.services.chunking import chunk_document
from app.services.vector_store import VectorStore

DIMS = 256
MD = (
    "# FAQ\n\n## Warranty\n\nThe warranty lasts two years.\n\n"
    "## Reset\n\nHold the button to reset the lamp."
)


class FakeEmbedder:
    """Deterministic stand-in for Ollama: hashes each word into one of DIMS slots."""

    model = "fake"

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * DIMS
        for word in re.findall(r"\w+", text.lower()):
            vec[zlib.crc32(word.encode()) % DIMS] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_chunks():
    doc = ExtractedDocument(
        doc_id="d1",
        filename="faq.md",
        file_type="md",
        size_bytes=len(MD),
        blocks=[TextBlock(text=MD)],
    )
    return chunk_document(doc, 1000, 150)


def test_search_finds_relevant_chunk(tmp_path):
    fake, store = FakeEmbedder(), VectorStore(tmp_path, "fake")
    chunks = make_chunks()
    store.replace_document(
        "d1", chunks, fake.embed_documents([c.embedding_text() for c in chunks])
    )
    hits = store.search(fake.embed_query("how long does the warranty last"), top_k=2)
    assert hits[0].section == "FAQ > Warranty"
    assert hits[0].score > hits[1].score


def test_reindexing_does_not_duplicate(tmp_path):
    fake, store = FakeEmbedder(), VectorStore(tmp_path, "fake")
    chunks = make_chunks()
    vectors = fake.embed_documents([c.embedding_text() for c in chunks])
    store.replace_document("d1", chunks, vectors)
    store.replace_document("d1", chunks, vectors)
    assert store.count() == len(chunks)


def test_delete_document(tmp_path):
    fake, store = FakeEmbedder(), VectorStore(tmp_path, "fake")
    chunks = make_chunks()
    store.replace_document(
        "d1", chunks, fake.embed_documents([c.embedding_text() for c in chunks])
    )
    assert store.delete_document("d1") == len(chunks)
    assert store.count() == 0


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    fake, vectors = FakeEmbedder(), VectorStore(tmp_path / "chroma", "fake")
    app.dependency_overrides[get_embedder] = lambda: fake
    app.dependency_overrides[get_vector_store] = lambda: vectors
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
    get_settings.cache_clear()


def test_upload_index_and_search_via_api(client):
    upload = client.post(
        "/documents", files={"file": ("faq.md", MD.encode(), "text/markdown")}
    )
    doc_id = upload.json()["doc_id"]
    assert client.post(f"/documents/{doc_id}/index").json()["chunks_indexed"] == 2

    resp = client.post(
        "/search", json={"query": "warranty duration", "top_k": 1, "doc_id": doc_id}
    )
    assert resp.status_code == 200
    assert resp.json()["results"][0]["section"] == "FAQ > Warranty"
