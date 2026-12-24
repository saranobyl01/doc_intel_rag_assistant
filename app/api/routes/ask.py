from fastapi import APIRouter, Depends

from app.core.config import Settings, get_llm, get_settings
from app.core.dependencies import get_embedder, get_vector_store
from app.models.rag import AskRequest, AskResponse
from app.services.embeddings import OllamaEmbedder
from app.services.llm import OllamaChat
from app.services.rag import answer_question
from app.services.vector_store import VectorStore

router = APIRouter(tags=["ask"])


@router.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    settings: Settings = Depends(get_settings),
    embedder: OllamaEmbedder = Depends(get_embedder),
    vectors: VectorStore = Depends(get_vector_store),
    llm: OllamaChat = Depends(get_llm),
):
    """Ask a question about your indexed documents. Slow on CPU: expect seconds to a minute."""
    return answer_question(
        request.question,
        settings,
        embedder,
        vectors,
        llm,
        request.top_k,
        str(request.doc_id) if request.doc_id else None,
    )
