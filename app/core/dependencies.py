from functools import lru_cache

from app.core.config import get_settings
from app.services.embeddings import OllamaEmbedder
from app.services.index_jobs import IndexJobs
from app.services.vector_store import VectorStore


@lru_cache
def get_embedder() -> OllamaEmbedder:
    s = get_settings()
    return OllamaEmbedder(s.ollama_base_url, s.embedding_model, s.embed_batch_size)


@lru_cache
def get_vector_store() -> VectorStore:
    s = get_settings()
    return VectorStore(s.chroma_dir, s.embedding_model)


@lru_cache
def get_index_jobs() -> IndexJobs:
    return IndexJobs()
