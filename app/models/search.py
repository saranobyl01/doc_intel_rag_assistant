from uuid import UUID

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=20, description="How many chunks to return")
    doc_id: UUID | None = Field(None, description="Restrict the search to one document")


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    page: int | None = None
    section: str | None = None
    text: str
    score: float  # cosine similarity: higher = more similar
    via: str = "meaning"  # why it passed the gate: "meaning", "keywords" or "meaning + keywords"


class SearchResponse(BaseModel):
    query: str
    results: list[SearchHit]


class IndexResult(BaseModel):
    doc_id: str
    chunks_indexed: int
    embedding_model: str
