from uuid import UUID

from fastapi import APIRouter, Depends, File, UploadFile

from app.core.config import Settings, get_settings
from app.models.documents import DocumentSummary, ExtractedDocument
from app.services.document_store import DocumentStore
from app.services.ingestion import ingest_upload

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
