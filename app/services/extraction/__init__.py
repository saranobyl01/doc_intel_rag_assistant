import logging
from collections.abc import Callable
from pathlib import Path

from app.core.exceptions import ExtractionError, UnsupportedFileTypeError
from app.models.documents import TextBlock
from app.services.extraction.docx import extract_docx
from app.services.extraction.pdf import extract_pdf
from app.services.extraction.text import extract_text_file

logger = logging.getLogger(__name__)

EXTRACTORS: dict[str, Callable[[Path], list[TextBlock]]] = {
    ".pdf": extract_pdf,
    ".docx": extract_docx,
    ".txt": extract_text_file,
    ".md": extract_text_file,
    ".markdown": extract_text_file,
}
SUPPORTED_EXTENSIONS = set(EXTRACTORS)


def extract_blocks(path: Path) -> list[TextBlock]:
    extractor = EXTRACTORS.get(path.suffix.lower())
    if extractor is None:
        raise UnsupportedFileTypeError(f"Unsupported file type: {path.suffix}")
    try:
        blocks = extractor(path)
    except ExtractionError:
        raise
    except Exception as exc:  # corrupt file, parser bug, etc.
        logger.exception("Extractor crashed on %s", path.name)
        raise ExtractionError("Could not read this file. It may be corrupted.") from exc

    if not any(b.text.strip() for b in blocks):
        raise ExtractionError(
            "No text found. If this is a scanned PDF, it needs OCR (not supported yet)."
        )
    return blocks
