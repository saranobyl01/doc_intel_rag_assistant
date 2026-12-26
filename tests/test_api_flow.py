from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_llm, get_settings
from app.core.exceptions import LLMServiceError
from app.main import app
from app.services.health import _normalize
from tests.test_vector_search import MD


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def upload(client, index=True):
    return client.post(
        "/documents",
        params={"index": str(index).lower()},
        files={"file": ("faq.md", MD.encode(), "text/markdown")},
    )


def test_upload_is_indexed_in_background(client):
    response = upload(client)
    assert response.status_code == 201
    assert response.json()["index_status"] == "queued"
    doc = client.get("/documents").json()[
        0
    ]  # the test client finishes background tasks first
    assert doc["index_status"] == "indexed"
    assert doc["chunk_count"] == 2


def test_upload_without_indexing(client):
    upload(client, index=False)
    assert client.get("/documents").json()[0]["index_status"] == "not_indexed"


def test_delete_removes_everything(client):
    doc_id = upload(client).json()["doc_id"]
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get("/documents").json() == []
    assert list(get_settings().upload_dir.glob("*")) == []
    assert client.get(f"/documents/{doc_id}").status_code == 404
    assert client.post("/search", json={"query": "warranty"}).json()["results"] == []


def test_delete_unknown_document_uses_error_envelope(client):
    response = client.delete(f"/documents/{uuid4()}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"


def test_validation_errors_use_the_same_envelope(client):
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_ask_stream_sends_sources_tokens_and_done(client):
    upload(client)
    response = client.post(
        "/ask/stream", json={"question": "how long does the warranty last"}
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [line for line in response.text.splitlines() if line.startswith("event:")]
    assert events[0] == "event: sources"
    assert events[-1] == "event: done"
    assert "event: token" in events
    assert "Two years" in response.text


def test_stream_reports_llm_failure_as_an_event(client):
    class BrokenLLM:
        def stream(self, messages):
            raise LLMServiceError("Cannot reach Ollama.")
            yield  # makes this function a generator

    upload(client)
    app.dependency_overrides[get_llm] = lambda: BrokenLLM()
    response = client.post(
        "/ask/stream", json={"question": "how long does the warranty last"}
    )
    assert (
        response.status_code == 200
    )  # headers were already sent, so the error is an event
    assert "event: error" in response.text
    assert "Cannot reach Ollama." in response.text


def test_model_names_are_normalized():
    assert _normalize("nomic-embed-text") == "nomic-embed-text:latest"
    assert _normalize("qwen2.5:3b") == "qwen2.5:3b"
