import logging
from pathlib import Path

from app.models.documents import TextBlock

logger = logging.getLogger(__name__)


def extract_text_file(path: Path) -> list[TextBlock]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")  # utf-8, also strips an invisible BOM marker
    except UnicodeDecodeError:
        logger.warning("%s is not valid UTF-8; falling back to cp1252", path.name)
        text = raw.decode("cp1252", errors="replace")
    return [TextBlock(page=None, text=text)]
