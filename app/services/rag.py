import logging
import re
import time
from collections.abc import Iterator

from app.core.config import Settings
from app.models.rag import AskResponse, Source
from app.services.embeddings import OllamaEmbedder
from app.services.llm import OllamaChat
from app.services.prompts import NO_ANSWER, build_messages
from app.services.retrieval import retrieve
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)
_CITATION = re.compile(r"\[(\d+)\]")


def answer_stream(
    question: str,
    settings: Settings,
    embedder: OllamaEmbedder,
    vectors: VectorStore,
    llm: OllamaChat,
    top_k: int | None = None,
    doc_id: str | None = None,
) -> Iterator[dict]:
    """Yields: {"type": "sources"}, many {"type": "token"}, then {"type": "done"}."""
    started = time.perf_counter()
    sources = retrieve(question, settings, embedder, vectors, top_k, doc_id)
    retrieval_ms = int((time.perf_counter() - started) * 1000)
    yield {"type": "sources", "sources": sources}

    if not sources:  # nothing relevant: skip the slow LLM entirely
        yield {"type": "token", "text": NO_ANSWER}
        yield {
            "type": "done",
            "found": False,
            "cited": [],
            "timings_ms": {"retrieval": retrieval_ms, "total": retrieval_ms},
        }
        return

    first_token_ms = None
    parts: list[str] = []
    for piece in llm.stream(build_messages(question, sources)):
        if first_token_ms is None:
            first_token_ms = int((time.perf_counter() - started) * 1000)
        parts.append(piece)
        yield {"type": "token", "text": piece}

    answer = "".join(parts)
    # Keep only citation numbers that really exist; small models sometimes invent them.
    cited = sorted(
        {int(n) for n in _CITATION.findall(answer) if 1 <= int(n) <= len(sources)}
    )
    total_ms = int((time.perf_counter() - started) * 1000)
    logger.info("Answered in %d ms (first token at %s ms)", total_ms, first_token_ms)
    yield {
        "type": "done",
        "found": True,
        "cited": cited,
        "timings_ms": {
            "retrieval": retrieval_ms,
            "first_token": first_token_ms or total_ms,
            "total": total_ms,
        },
    }


def answer_question(
    question: str,
    settings: Settings,
    embedder: OllamaEmbedder,
    vectors: VectorStore,
    llm: OllamaChat,
    top_k: int | None = None,
    doc_id: str | None = None,
) -> AskResponse:
    """Non-streaming version: collect all events into one response."""
    sources: list[Source] = []
    tokens: list[str] = []
    done: dict = {}
    for event in answer_stream(
        question, settings, embedder, vectors, llm, top_k, doc_id
    ):
        if event["type"] == "sources":
            sources = event["sources"]
        elif event["type"] == "token":
            tokens.append(event["text"])
        else:
            done = event
    for source in sources:
        source.cited = source.n in done["cited"]
    return AskResponse(
        question=question,
        answer="".join(tokens).strip(),
        found=done["found"],
        sources=sources,
        timings_ms=done["timings_ms"],
    )
