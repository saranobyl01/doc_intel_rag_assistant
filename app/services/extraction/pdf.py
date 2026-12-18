from pathlib import Path

from pypdf import PdfReader

from app.core.exceptions import ExtractionError
from app.models.documents import TextBlock


def extract_pdf(path: Path) -> list[TextBlock]:
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ExtractionError("This PDF is password-protected and cannot be read.")

    blocks = []
    for page_number, page in enumerate(reader.pages, start=1):  # humans count from 1
        text = (page.extract_text() or "").strip()
        if text:
            blocks.append(TextBlock(page=page_number, text=text))
    return blocks
