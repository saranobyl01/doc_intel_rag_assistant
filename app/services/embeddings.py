import logging

import httpx

from app.core.exceptions import EmbeddingServiceError

logger = logging.getLogger(__name__)

# (document_prefix, query_prefix). Models not listed here get no prefixes.
MODEL_PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "qwen3-embedding": (
        "",
        "Instruct: Given a question, retrieve passages that answer it\nQuery: ",
    ),
}


def _prefixes_for(model: str) -> tuple[str, str]:
    return MODEL_PREFIXES.get(model.split(":")[0], ("", ""))  # "name:tag" -> "name"


class OllamaEmbedder:
    """Turns text into vectors by calling Ollama's /api/embed endpoint."""

    def __init__(
        self, base_url: str, model: str, batch_size: int = 16, timeout: float = 120.0
    ):
        self.model = model
        self.batch_size = batch_size
        self._doc_prefix, self._query_prefix = _prefixes_for(model)
        # The first call can be slow because Ollama has to load the model into RAM.
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self._client.post(
                "/api/embed", json={"model": self.model, "input": texts}
            )
        except httpx.ConnectError as exc:
            raise EmbeddingServiceError(
                "Cannot reach Ollama. Is it running? (try: ollama serve)"
            ) from exc
        except httpx.TimeoutException as exc:
            raise EmbeddingServiceError(
                "Ollama took too long to respond while embedding."
            ) from exc

        if response.status_code == 404:
            raise EmbeddingServiceError(
                f"Embedding model '{self.model}' is not installed. Run: ollama pull {self.model}"
            )
        if response.is_error:
            logger.error(
                "Ollama error %s: %s", response.status_code, response.text[:300]
            )
            raise EmbeddingServiceError(
                f"Ollama returned an error ({response.status_code})."
            )

        embeddings = response.json().get("embeddings", [])
        if len(embeddings) != len(texts):
            raise EmbeddingServiceError(
                "Ollama returned an unexpected number of embeddings."
            )
        return embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [
                self._doc_prefix + t for t in texts[start : start + self.batch_size]
            ]
            vectors.extend(self._embed(batch))
            logger.debug("Embedded %d/%d texts", len(vectors), len(texts))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._query_prefix + text])[0]
