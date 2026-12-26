import logging
import re
from collections import Counter
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.models.chunk import Chunk
from app.models.search import SearchHit

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, path: Path, embedding_model: str):
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        # One collection per embedding model: vectors from different models must never mix.
        slug = re.sub(r"[^a-zA-Z0-9_-]", "_", embedding_model)
        self.collection_name = f"chunks_{slug}"
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},  # compare by angle, as explained above
        )

    def count(self) -> int:
        return self._collection.count()

    def replace_document(
        self, doc_id: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> None:
        """Swap a document's old chunks for new ones. Vectors must already exist,
        so a failed embedding never wipes the previous index."""
        self._collection.delete(where={"doc_id": doc_id})
        metadatas = []
        for c in chunks:
            meta: dict = {
                "doc_id": c.doc_id,
                "filename": c.filename,
                "chunk_index": c.chunk_index,
            }
            if c.page is not None:  # Chroma does not accept None values
                meta["page"] = c.page
            if c.section is not None:
                meta["section"] = c.section
            metadatas.append(meta)
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],  # raw text, for display and for the LLM
            metadatas=metadatas,
        )

    def delete_document(self, doc_id: str) -> int:
        existing = self._collection.get(where={"doc_id": doc_id}, include=[])["ids"]
        if existing:
            self._collection.delete(ids=existing)
        return len(existing)

    def search(
        self, vector: list[float], top_k: int, doc_id: str | None = None
    ) -> list[SearchHit]:
        total = self._collection.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, total),
            where={"doc_id": doc_id} if doc_id else None,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            hits.append(
                SearchHit(
                    chunk_id=chunk_id,
                    doc_id=meta["doc_id"],
                    filename=meta["filename"],
                    chunk_index=meta["chunk_index"],
                    page=meta.get("page"),
                    section=meta.get("section"),
                    text=text,
                    score=round(1.0 - distance, 4),  # distance -> similarity
                )
            )
        return hits

        def chunk_counts(self) -> dict[str, int]:
            """How many chunks each document has in the index: {doc_id: count}."""
            metadatas = self._collection.get(include=["metadatas"])["metadatas"]
            return dict(Counter(m["doc_id"] for m in metadatas))
