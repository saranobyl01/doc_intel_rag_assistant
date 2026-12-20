import logging
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings
from app.core.exceptions import FileTooLargeError, UnsupportedFileTypeError
from app.models.documents import ExtractedDocument
from app.services.document_store import DocumentStore
from app.services.extraction import SUPPORTED_EXTENSIONS, extract_blocks

logger = logging.getLogger(__name__)
CHUNK_SIZE = 1024 * 1024  # read uploads 1 MB at a time


async def _save_upload(file: UploadFile, dest: Path, max_bytes: int) -> int:
    size = 0
    try:
        with dest.open("wb") as out:
            while chunk := await file.read(CHUNK_SIZE):
                size += len(chunk)
                if size > max_bytes:
                    raise FileTooLargeError(
                        f"File exceeds the {max_bytes // (1024 * 1024)} MB limit."
                    )
                out.write(chunk)
    except Exception:
        dest.unlink(missing_ok=True)  # never leave half-written files behind
        raise
    return size


async def ingest_upload(
    file: UploadFile, settings: Settings, store: DocumentStore
) -> ExtractedDocument:
    original_name = Path(file.filename or "unnamed").name  # strip any directory parts
    ext = Path(original_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"'{ext or 'no extension'}' is not supported. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    doc_id = str(uuid4())
    dest = settings.upload_dir / f"{doc_id}{ext}"
    size = await _save_upload(file, dest, settings.max_upload_bytes)

    try:
        blocks = await run_in_threadpool(extract_blocks, dest)
    except Exception:
        dest.unlink(missing_ok=True)
        raise

    doc = ExtractedDocument(
        doc_id=doc_id,
        filename=original_name,
        file_type=ext.lstrip("."),
        size_bytes=size,
        blocks=blocks,
    )
    store.save(doc)
    logger.info(
        "Ingested %s as %s (%d blocks, %d bytes)",
        original_name,
        doc_id,
        len(blocks),
        size,
    )
    return doc
