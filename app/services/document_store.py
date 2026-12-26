import json
from pathlib import Path
from uuid import UUID

from app.core.exceptions import DocumentNotFoundError
from app.models.documents import ExtractedDocument


class DocumentStore:
    def __init__(self, directory: Path):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, doc: ExtractedDocument) -> None:
        (self.directory / f"{doc.doc_id}.json").write_text(
            doc.model_dump_json(indent=2), encoding="utf-8"
        )

    def get(self, doc_id: UUID) -> ExtractedDocument:
        path = self.directory / f"{doc_id}.json"
        if not path.exists():
            raise DocumentNotFoundError(f"No document with id {doc_id}")
        return ExtractedDocument.model_validate(
            json.loads(path.read_text(encoding="utf-8"))
        )

    def list(self) -> list[ExtractedDocument]:
        docs = [
            ExtractedDocument.model_validate(json.loads(p.read_text(encoding="utf-8")))
            for p in self.directory.glob("*.json")
        ]
        return sorted(docs, key=lambda d: d.created_at, reverse=True)

        def delete(self, doc_id: UUID) -> None:
            path = self.directory / f"{doc_id}.json"
            if not path.exists():
                raise DocumentNotFoundError(f"No document with id {doc_id}")
            path.unlink()
