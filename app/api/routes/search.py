import logging
import time

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.dependencies import get_embedder, get_vector_store
from app.models.search import SearchRequest, SearchResponse
from app.services.embeddings import OllamaEmbedder
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)
router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
def search(
    request: SearchRequest,
    embedder: OllamaEmbedder = Depends(get_embedder),
    vectors: VectorStore = Depends(get_vector_store),
):
    """Semantic search: find the chunks whose meaning is closest to the query."""
    started = time.perf_counter()
    query_vector = embedder.embed_query(request.query)
    hits = vectors.search(
        query_vector, request.top_k, str(request.doc_id) if request.doc_id else None
    )
    logger.info(
        "Search %r -> %d hits in %.0f ms",
        request.query,
        len(hits),
        (time.perf_counter() - started) * 1000,
    )
    return SearchResponse(query=request.query, results=hits)


@router.get("/index/stats")
def index_stats(
    settings: Settings = Depends(get_settings),
    vectors: VectorStore = Depends(get_vector_store),
):
    return {
        "embedding_model": settings.embedding_model,
        "collection": vectors.collection_name,
        "chunk_count": vectors.count(),
    }
