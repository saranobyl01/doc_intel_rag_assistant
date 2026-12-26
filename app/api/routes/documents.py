import logging
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Query,
    Response,
    UploadFile,
)

from app.core.config import Settings, get_settings
from app.core.dependencies import get_embedder, get_index_jobs, get_vector_store
from app.core.exceptions import DocumentBusyError
from app.models.chunk import Chunk
from app.models.documents import DocumentSummary, ExtractedDocument
from app.models.search import IndexResult
from app.services.chunking import chunk_document
from app.services.document_store import DocumentStore
from app.services.embeddings import OllamaEmbedder
from app.services.index_jobs import IndexJobs, run_indexing_job
from app.services.indexing import index_document
from app.services.ingestion import ingest_upload
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


def get_store(settings: Settings = Depends(get_settings)) -> DocumentStore:
    return DocumentStore(settings.extracted_dir)


def _summarize(
    doc: ExtractedDocument, counts: dict[str, int], jobs: IndexJobs
) -> DocumentSummary:
    summary = DocumentSummary.from_document(doc)
    job = jobs.get(doc.doc_id)
    if job:  # queued / indexing / failed
        summary.index_status, summary.index_error = job
    else:  # otherwise the vector index is the source of truth
        summary.chunk_count = counts.get(doc.doc_id, 0)
        summary.index_status = "indexed" if summary.chunk_count else "not_indexed"
    return summary


@router.post("", response_model=DocumentSummary, status_code=201)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    index: bool = Query(
        True, description="Embed the document in the background after upload"
    ),
    settings: Settings = Depends(get_settings),
    store: DocumentStore = Depends(get_store),
    embedder: OllamaEmbedder = Depends(get_embedder),
    vectors: VectorStore = Depends(get_vector_store),
    jobs: IndexJobs = Depends(get_index_jobs),
):
    """Upload a document. Text is extracted immediately; indexing continues in the background."""
    doc = await ingest_upload(file, settings, store)
    summary = DocumentSummary.from_document(doc)
    if index:
        jobs.set(doc.doc_id, "queued")
        background_tasks.add_task(
            run_indexing_job, doc.doc_id, settings, store, jobs, embedder, vectors
        )
        summary.index_status = "queued"
    return summary


@router.get("", response_model=list[DocumentSummary])
def list_documents(
    store: DocumentStore = Depends(get_store),
    vectors: VectorStore = Depends(get_vector_store),
    jobs: IndexJobs = Depends(get_index_jobs),
):
    counts = vectors.chunk_counts()
    return [_summarize(d, counts, jobs) for d in store.list()]


@router.get("/{doc_id}", response_model=ExtractedDocument)
def get_document(doc_id: UUID, store: DocumentStore = Depends(get_store)):
    """Return the full extracted text (handy for debugging extraction quality)."""
    return store.get(doc_id)


@router.get("/{doc_id}/chunks", response_model=list[Chunk])
def preview_chunks(
    doc_id: UUID,
    chunk_size: int | None = Query(
        None, ge=200, le=4000, description="Max characters per chunk"
    ),
    overlap: int | None = Query(
        None, ge=0, le=1000, description="Characters shared by neighbouring chunks"
    ),
    settings: Settings = Depends(get_settings),
    store: DocumentStore = Depends(get_store),
):
    """Clean and chunk a stored document on the fly. Use it to experiment with sizes."""
    doc = store.get(doc_id)
    return chunk_document(
        doc,
        chunk_size or settings.chunk_size_chars,
        settings.chunk_overlap_chars if overlap is None else overlap,
    )


@router.post("/{doc_id}/index", response_model=IndexResult)
def index_doc(
    doc_id: UUID,
    settings: Settings = Depends(get_settings),
    store: DocumentStore = Depends(get_store),
    embedder: OllamaEmbedder = Depends(get_embedder),
    vectors: VectorStore = Depends(get_vector_store),
    jobs: IndexJobs = Depends(get_index_jobs),
):
    """Index synchronously (waits until done). Handy for debugging; the UI uses background indexing."""
    if jobs.is_busy(str(doc_id)):
        raise DocumentBusyError("This document is already being indexed.")
    doc = store.get(doc_id)
    count = index_document(doc, settings, embedder, vectors)
    jobs.clear(doc.doc_id)
    return IndexResult(
        doc_id=doc.doc_id,
        chunks_indexed=count,
        embedding_model=settings.embedding_model,
    )


@router.delete("/{doc_id}/index")
def remove_from_index(doc_id: UUID, vectors: VectorStore = Depends(get_vector_store)):
    """Remove a document's chunks from the vector index (the stored file stays)."""
    return {
        "doc_id": str(doc_id),
        "chunks_removed": vectors.delete_document(str(doc_id)),
    }


@router.delete("/{doc_id}", status_code=204)
def delete_document(
    doc_id: UUID,
    settings: Settings = Depends(get_settings),
    store: DocumentStore = Depends(get_store),
    vectors: VectorStore = Depends(get_vector_store),
    jobs: IndexJobs = Depends(get_index_jobs),
):
    """Delete a document completely: vectors, extracted text and the original upload."""
    key = str(doc_id)
    store.get(doc_id)  # raises 404 if it doesn't exist
    if jobs.is_busy(key):
        raise DocumentBusyError(
            "This document is still being indexed. Try again in a moment."
        )
    vectors.delete_document(key)
    for path in settings.upload_dir.glob(
        f"{key}.*"
    ):  # safe: doc_id was validated as a UUID
        path.unlink(missing_ok=True)
    store.delete(
        doc_id
    )  # last, because this file is the record that the document exists
    jobs.clear(key)
    logger.info("Deleted document %s", key)
    return Response(status_code=204)
