from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, UploadFile

from app.core.config import Settings, get_settings
from app.core.dependencies import get_embedder, get_vector_store
from app.models.chunk import Chunk
from app.models.documents import DocumentSummary, ExtractedDocument
from app.models.search import IndexResult
from app.services.chunking import chunk_document
from app.services.document_store import DocumentStore
from app.services.embeddings import OllamaEmbedder
from app.services.indexing import index_document
from app.services.ingestion import ingest_upload
from app.services.vector_store import VectorStore

router = APIRouter(prefix="/documents", tags=["documents"])


def get_store(settings: Settings = Depends(get_settings)) -> DocumentStore:
    return DocumentStore(settings.extracted_dir)


@router.post("", response_model=DocumentSummary, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    store: DocumentStore = Depends(get_store),
):
    """Upload a PDF, DOCX, TXT or Markdown file and extract its text."""
    doc = await ingest_upload(file, settings, store)
    return DocumentSummary.from_document(doc)


@router.get("", response_model=list[DocumentSummary])
def list_documents(store: DocumentStore = Depends(get_store)):
    return [DocumentSummary.from_document(d) for d in store.list()]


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
):
    """Embed a stored document and add it to the vector index (safe to repeat)."""
    doc = store.get(doc_id)
    count = index_document(doc, settings, embedder, vectors)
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
