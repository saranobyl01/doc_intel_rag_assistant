from fastapi import APIRouter, Depends, Response

from app.core.config import Settings, get_settings
from app.core.dependencies import get_vector_store
from app.services.health import check_ollama
from app.services.vector_store import VectorStore

router = APIRouter(tags=["health"])


@router.get("/health")
def health(settings: Settings = Depends(get_settings)) -> dict:
    """Liveness: is the server process up? Cheap and always fast."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.environment,
    }


@router.get("/health/ready")
def ready(
    response: Response,
    settings: Settings = Depends(get_settings),
    vectors: VectorStore = Depends(get_vector_store),
):
    """Readiness: can the app actually answer questions? Checks Ollama and the models."""
    checks: dict = check_ollama(settings)
    checks["indexed_chunks"] = vectors.count()
    ok = checks["ollama"] and checks["llm_model"] and checks["embedding_model"]
    if not ok:
        response.status_code = 503
    return {"status": "ok" if ok else "degraded", "checks": checks}
