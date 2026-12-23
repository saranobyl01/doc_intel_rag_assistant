from app.core.config import get_settings
from app.core.dependencies import get_embedder, get_vector_store
from app.core.logging import setup_logging
from app.services.document_store import DocumentStore
from app.services.indexing import index_document

settings = get_settings()
setup_logging(settings.log_level)
store = DocumentStore(settings.extracted_dir)
for doc in store.list():
    count = index_document(doc, settings, get_embedder(), get_vector_store())
    print(f"{doc.filename}: {count} chunk(s)")
print("Total chunks in index:", get_vector_store().count())
