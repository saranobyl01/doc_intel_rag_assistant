from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.models.documents import TextBlock


def _heading_prefix(paragraph: Paragraph) -> str:
    """Turn Word 'Heading 2' style into Markdown '## ' (useful for chunking in Phase 2)."""
    style_name = getattr(paragraph.style, "name", "") or ""
    if style_name.startswith("Heading"):
        try:
            return "#" * int(style_name.split()[-1]) + " "
        except ValueError:
            return "# "
    return ""


def extract_docx(path: Path) -> list[TextBlock]:
    doc = Document(str(path))
    lines: list[str] = []

    # Walk the body in order so tables appear where they actually sit in the document.
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            paragraph = Paragraph(child, doc)
            text = paragraph.text.strip()
            if text:
                lines.append(_heading_prefix(paragraph) + text)
        elif child.tag.endswith("}tbl"):
            table = Table(child, doc)
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                lines.append(" | ".join(cells))

    text = "\n".join(lines)
    return [TextBlock(page=None, text=text)] if text.strip() else []
