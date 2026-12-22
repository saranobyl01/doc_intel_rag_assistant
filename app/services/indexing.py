import logging

from app.core.config import Settings
from app.core.exceptions import ExtractionError
from app.models.documents import ExtractedDocument
from app.services.chunking import chunk_document
from app.services.embeddings import OllamaEmbedder
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


def index_document(
    doc: ExtractedDocument,
    settings: Settings,
    embedder: OllamaEmbedder,
    vectors: VectorStore,
) -> int:
    """Clean, chunk, embed and store one document. Safe to run repeatedly."""
    chunks = chunk_document(
        doc, settings.chunk_size_chars, settings.chunk_overlap_chars
    )
    if not chunks:
        raise ExtractionError("This document has no text to index.")
    embeddings = embedder.embed_documents([c.embedding_text() for c in chunks])
    vectors.replace_document(doc.doc_id, chunks, embeddings)
    logger.info("Indexed %s: %d chunks", doc.filename, len(chunks))
    return len(chunks)
