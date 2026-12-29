from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from app.services.llm import OllamaChat


class Settings(BaseSettings):
    """All app configuration. Values come from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "DocIntel RAG Assistant"
    environment: str = "development"
    log_level: str = "INFO"
    data_dir: Path = Path("data")
    max_upload_mb: int = 20
    chunk_size_chars: int = 1000
    chunk_overlap_chars: int = 150
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    embed_batch_size: int = 16
    llm_model: str = "qwen2.5:3b"
    llm_num_ctx: int = 4096
    llm_temperature: float = 0.1
    llm_max_tokens: int = 512
    llm_keep_alive: str = "30m"
    llm_disable_thinking: bool = False
    rag_top_k: int = 4
    rag_min_score: float = 0.62
    rag_max_context_chars: int = 4000
    rag_hybrid: bool = True
    rag_decompose: bool = True
    rag_candidates: int = (
        12  # how many results each search pulls before fusion and gating
    )

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def extracted_dir(self) -> Path:
        return self.data_dir / "extracted"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def lexical_db_path(self) -> Path:
        return self.data_dir / "lexical.sqlite3"


@lru_cache
def get_settings() -> Settings:
    """Create Settings once and reuse it (lru_cache = remember the result)."""
    return Settings()


@lru_cache
def get_llm() -> OllamaChat:
    s = get_settings()
    return OllamaChat(
        s.ollama_base_url,
        s.llm_model,
        s.llm_num_ctx,
        s.llm_temperature,
        s.llm_max_tokens,
        s.llm_keep_alive,
        s.llm_disable_thinking,
    )
