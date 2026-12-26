import json
import logging
from collections.abc import Iterator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.core.config import Settings, get_llm, get_settings
from app.core.dependencies import get_embedder, get_vector_store
from app.core.exceptions import AppError
from app.models.rag import AskRequest, AskResponse
from app.services.embeddings import OllamaEmbedder
from app.services.llm import OllamaChat
from app.services.rag import answer_question, answer_stream
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)
router = APIRouter(tags=["ask"])


def _sse(event: str, data: dict) -> str:
    """One Server-Sent Event. json.dumps escapes newlines, so `data:` stays on one line."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    settings: Settings = Depends(get_settings),
    embedder: OllamaEmbedder = Depends(get_embedder),
    vectors: VectorStore = Depends(get_vector_store),
    llm: OllamaChat = Depends(get_llm),
):
    """Ask a question and wait for the complete answer (slow on CPU; prefer /ask/stream)."""
    return answer_question(
        request.question,
        settings,
        embedder,
        vectors,
        llm,
        request.top_k,
        str(request.doc_id) if request.doc_id else None,
    )


def _event_stream(
    question, settings, embedder, vectors, llm, top_k, doc_id
) -> Iterator[str]:
    try:
        for event in answer_stream(
            question, settings, embedder, vectors, llm, top_k, doc_id
        ):
            if event["type"] == "sources":
                yield _sse(
                    "sources",
                    {"sources": [s.model_dump(mode="json") for s in event["sources"]]},
                )
            elif event["type"] == "token":
                yield _sse("token", {"text": event["text"]})
            else:
                yield _sse("done", {k: v for k, v in event.items() if k != "type"})
    except (
        AppError
    ) as exc:  # the HTTP status is already 200, so errors travel as events
        logger.warning("Stream failed: %s", exc.message)
        yield _sse("error", {"code": exc.code, "message": exc.message})
    except Exception:
        logger.exception("Stream crashed")
        yield _sse(
            "error",
            {
                "code": "internal_error",
                "message": "Something went wrong on the server.",
            },
        )


@router.post("/ask/stream")
def ask_stream(
    request: AskRequest,
    settings: Settings = Depends(get_settings),
    embedder: OllamaEmbedder = Depends(get_embedder),
    vectors: VectorStore = Depends(get_vector_store),
    llm: OllamaChat = Depends(get_llm),
):
    """Ask a question and receive the answer as Server-Sent Events: sources, token..., done."""
    stream = _event_stream(
        request.question,
        settings,
        embedder,
        vectors,
        llm,
        request.top_k,
        str(request.doc_id) if request.doc_id else None,
    )
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },  # stop proxies from buffering
    )
