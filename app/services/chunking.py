import logging
import re

from app.core.exceptions import InvalidParameterError
from app.models.chunk import Chunk
from app.models.documents import ExtractedDocument
from app.services.cleaning import clean_blocks

logger = logging.getLogger(__name__)

# Biggest natural boundary first, smallest last.
SEPARATORS = ["\n\n", "\n", ". ", " "]
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_HEADING_TYPES = {"md", "markdown", "docx"}  # our DOCX extractor emits '#' headings too


def _split_recursive(text: str, limit: int, separators: list[str]) -> list[str]:
    """Break text into pieces of at most `limit` chars, using the biggest
    natural boundary possible. The separator stays attached to the piece."""
    if len(text) <= limit:
        return [text]
    if not separators:  # last resort: no boundary left, cut by force
        return [text[i : i + limit] for i in range(0, len(text), limit)]

    sep, finer = separators[0], separators[1:]
    parts = text.split(sep)
    if len(parts) == 1:  # this separator doesn't occur; try a finer one
        return _split_recursive(text, limit, finer)

    pieces: list[str] = []
    for i, part in enumerate(parts):
        piece = part + sep if i < len(parts) - 1 else part
        if not piece.strip():
            continue
        pieces.extend(
            _split_recursive(piece, limit, finer) if len(piece) > limit else [piece]
        )
    return pieces


def _overlap_tail(text: str, overlap: int) -> str:
    """Last ~`overlap` chars of text, starting at a word boundary (never mid-word)."""
    if overlap <= 0:
        return ""
    tail = text[-overlap:]
    match = re.search(r"\s", tail)
    return tail[match.end() :] if match else ""


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    """Glue small pieces together up to `size`; start each new chunk with an overlap."""
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current.strip() and len(current) + len(piece) > size:
            chunks.append(current.strip())
            current = _overlap_tail(current, overlap) + piece
        else:
            current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    # Pieces are capped at size-overlap so that (overlap + piece) never exceeds `size`.
    return _merge(_split_recursive(text, size - overlap, SEPARATORS), size, overlap)


def _split_sections(text: str) -> list[tuple[str | None, str]]:
    """Split Markdown-style text at headings. Returns (heading_path, body) pairs,
    e.g. ("Guide > Setup", "Install it.")."""
    sections: list[tuple[str | None, str]] = []
    stack: list[tuple[int, str]] = []  # current heading hierarchy: (level, title)
    buffer: list[str] = []
    in_code = False

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((" > ".join(title for _, title in stack) or None, body))
        buffer.clear()

    for line in text.split("\n"):
        if line.lstrip().startswith("```"):  # '# comment' inside code is not a heading
            in_code = not in_code
        match = None if in_code else _HEADING.match(line)
        if match:
            flush()
            level = len(match.group(1))
            while (
                stack and stack[-1][0] >= level
            ):  # a new "##" closes the previous "##"
                stack.pop()
            stack.append((level, match.group(2)))
        else:
            buffer.append(line)
    flush()
    return sections


def chunk_document(
    doc: ExtractedDocument, chunk_size: int, overlap: int
) -> list[Chunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size // 2:
        raise InvalidParameterError(
            "overlap must be >= 0 and less than half of chunk_size."
        )

    blocks = clean_blocks(doc.blocks, doc.file_type)
    use_headings = doc.file_type in _HEADING_TYPES
    chunks: list[Chunk] = []

    for block in blocks:  # chunking per block keeps every chunk tied to ONE page
        sections = _split_sections(block.text) if use_headings else [(None, block.text)]
        for section, body in sections:
            for text in _chunk_text(body, chunk_size, overlap):
                index = len(chunks)
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}:{index}",
                        doc_id=doc.doc_id,
                        filename=doc.filename,
                        chunk_index=index,
                        text=text,
                        page=block.page,
                        section=section,
                    )
                )

    avg = sum(len(c.text) for c in chunks) // max(len(chunks), 1)
    logger.info(
        "Chunked %s into %d chunks (avg %d chars)", doc.filename, len(chunks), avg
    )
    return chunks
