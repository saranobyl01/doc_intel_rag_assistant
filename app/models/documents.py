from datetime import UTC, datetime

from pydantic import BaseModel, Field


class TextBlock(BaseModel):
    """A piece of extracted text. `page` is None for formats without pages."""

    page: int | None = None
    text: str


class ExtractedDocument(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    blocks: list[TextBlock]

    def full_text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)


class DocumentSummary(BaseModel):
    """Lightweight version returned by list/upload endpoints."""

    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    created_at: datetime
    page_count: int | None
    char_count: int
    preview: str
    index_status: str = (
        "not_indexed"  # not_indexed | queued | indexing | indexed | failed
    )
    chunk_count: int = 0
    index_error: str | None = None

    @classmethod
    def from_document(cls, doc: ExtractedDocument) -> "DocumentSummary":
        pages = [b.page for b in doc.blocks if b.page is not None]
        text = doc.full_text()
        return cls(
            doc_id=doc.doc_id,
            filename=doc.filename,
            file_type=doc.file_type,
            size_bytes=doc.size_bytes,
            created_at=doc.created_at,
            page_count=max(pages) if pages else None,
            char_count=len(text),
            preview=text[:200],
        )
