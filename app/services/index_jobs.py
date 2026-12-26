import logging
import threading
from uuid import UUID

from app.core.config import Settings
from app.core.exceptions import AppError
from app.services.document_store import DocumentStore
from app.services.embeddings import OllamaEmbedder
from app.services.indexing import index_document
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)

# Only one document is embedded at a time. Two jobs on a 4-core CPU would just slow each other down.
_INDEX_LOCK = threading.Lock()


class IndexJobs:
    """In-memory record of documents that are queued, indexing, or failed.
    Finished documents are not tracked here: 'indexed' is read from ChromaDB."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, tuple[str, str | None]] = {}

    def set(self, doc_id: str, status: str, error: str | None = None) -> None:
        with self._lock:
            self._jobs[doc_id] = (status, error)

    def get(self, doc_id: str) -> tuple[str, str | None] | None:
        with self._lock:
            return self._jobs.get(doc_id)

    def clear(self, doc_id: str) -> None:
        with self._lock:
            self._jobs.pop(doc_id, None)

    def is_busy(self, doc_id: str) -> bool:
        job = self.get(doc_id)
        return job is not None and job[0] in ("queued", "indexing")


def run_indexing_job(
    doc_id: str,
    settings: Settings,
    store: DocumentStore,
    jobs: IndexJobs,
    embedder: OllamaEmbedder,
    vectors: VectorStore,
) -> None:
    """Runs after the HTTP response was sent. Must never raise: nobody is listening."""
    with _INDEX_LOCK:
        jobs.set(doc_id, "indexing")
        try:
            index_document(store.get(UUID(doc_id)), settings, embedder, vectors)
        except AppError as exc:
            logger.warning("Indexing %s failed: %s", doc_id, exc.message)
            jobs.set(doc_id, "failed", exc.message)
        except Exception:
            logger.exception("Indexing %s crashed", doc_id)
            jobs.set(
                doc_id,
                "failed",
                "Unexpected error while indexing. See the server logs.",
            )
        else:
            jobs.clear(doc_id)
