import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))  # isolate test data
    get_settings.cache_clear()
    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_upload_txt_and_fetch(client):
    resp = client.post(
        "/documents", files={"file": ("a.txt", b"Hello RAG world", "text/plain")}
    )
    assert resp.status_code == 201
    doc_id = resp.json()["doc_id"]
    got = client.get(f"/documents/{doc_id}").json()
    assert got["blocks"][0]["text"] == "Hello RAG world"


def test_rejects_unsupported_type(client):
    resp = client.post("/documents", files={"file": ("x.png", b"data", "image/png")})
    assert resp.status_code == 415


def test_rejects_empty_file(client):
    resp = client.post(
        "/documents", files={"file": ("empty.txt", b"   ", "text/plain")}
    )
    assert resp.status_code == 422
