from uuid import UUID

from pydantic import BaseModel, Field

from app.models.search import SearchHit


class Source(SearchHit):
    """A retrieved chunk as the LLM sees it: numbered, so it can be cited as [n]."""

    n: int
    cited: bool = False


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=10, description="Defaults to RAG_TOP_K")
    doc_id: UUID | None = Field(None, description="Restrict to one document")


class AskResponse(BaseModel):
    question: str
    answer: str
    found: (
        bool  # False means nothing relevant was retrieved, so the LLM was never called
    )
    sources: list[Source]
    timings_ms: dict[str, int]
