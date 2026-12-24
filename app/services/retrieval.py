import logging

from app.core.config import Settings
from app.models.rag import Source
from app.services.embeddings import OllamaEmbedder
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


def retrieve(
    question: str,
    settings: Settings,
    embedder: OllamaEmbedder,
    vectors: VectorStore,
    top_k: int | None = None,
    doc_id: str | None = None,
) -> list[Source]:
    """Find the chunks to show the LLM: relevant enough, and small enough to fit."""
    hits = vectors.search(
        embedder.embed_query(question), top_k or settings.rag_top_k, doc_id
    )

    relevant = [h for h in hits if h.score >= settings.rag_min_score]  # the score gate
    sources: list[Source] = []
    used = 0
    for hit in relevant:  # already sorted best-first
        if sources and used + len(hit.text) > settings.rag_max_context_chars:
            break  # character budget reached, so we leave the weakest chunks out
        used += len(hit.text)
        sources.append(Source(n=len(sources) + 1, **hit.model_dump()))

    logger.info(
        "Retrieved %d hit(s), %d above threshold, %d used (%d chars)",
        len(hits),
        len(relevant),
        len(sources),
        used,
    )
    return sources
