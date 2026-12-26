import httpx

from app.core.config import Settings


def _normalize(model: str) -> str:
    """Ollama lists 'nomic-embed-text' as 'nomic-embed-text:latest'."""
    return model if ":" in model else f"{model}:latest"


def check_ollama(settings: Settings) -> dict[str, bool]:
    result = {"ollama": False, "llm_model": False, "embedding_model": False}
    try:
        response = httpx.get(
            f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=2.0
        )
        response.raise_for_status()
        installed = {_normalize(m["name"]) for m in response.json().get("models", [])}
    except (httpx.HTTPError, ValueError, KeyError):
        return result
    result["ollama"] = True
    result["llm_model"] = _normalize(settings.llm_model) in installed
    result["embedding_model"] = _normalize(settings.embedding_model) in installed
    return result
