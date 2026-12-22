from pydantic import BaseModel, computed_field


class Chunk(BaseModel):
    chunk_id: str  # "<doc_id>:<index>", unique and stable
    doc_id: str
    filename: str
    chunk_index: int  # position within the document
    text: str
    page: int | None = None
    section: str | None = None  # heading path, e.g. "Guide > Setup"

    @computed_field
    @property
    def char_count(self) -> int:
        return len(self.text)

    def embedding_text(self) -> str:
        """Text we will embed in Phase 3: the chunk plus a 'where am I' header."""
        header = f"{self.filename} > {self.section}" if self.section else self.filename
        return f"{header}\n{self.text}"
