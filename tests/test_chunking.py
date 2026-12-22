import pytest

from app.core.exceptions import InvalidParameterError
from app.models.documents import ExtractedDocument, TextBlock
from app.services.chunking import chunk_document


def make_doc(
    text: str, file_type: str = "txt", page: int | None = None
) -> ExtractedDocument:
    return ExtractedDocument(
        doc_id="d1",
        filename=f"x.{file_type}",
        file_type=file_type,
        size_bytes=len(text),
        blocks=[TextBlock(page=page, text=text)],
    )


LONG_TEXT = " ".join(f"Sentence number {i} is here." for i in range(200))


def test_small_document_is_one_chunk():
    chunks = chunk_document(make_doc("Short text."), 1000, 150)
    assert len(chunks) == 1
    assert chunks[0].text == "Short text."


def test_chunks_respect_max_size():
    chunks = chunk_document(make_doc(LONG_TEXT), 300, 50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)


def test_overlap_repeats_text_from_previous_chunk():
    chunks = chunk_document(make_doc(LONG_TEXT), 300, 50)
    assert chunks[1].text[:20] in chunks[0].text


def test_markdown_sections_carry_heading_path():
    md = "# Guide\n\nIntro text.\n\n## Setup\n\nInstall it.\n\n## Usage\n\nRun it."
    chunks = chunk_document(make_doc(md, "md"), 1000, 150)
    assert [c.section for c in chunks] == ["Guide", "Guide > Setup", "Guide > Usage"]
    assert chunks[1].text == "Install it."


def test_page_numbers_are_kept():
    chunks = chunk_document(make_doc("Page text.", "pdf", page=3), 1000, 150)
    assert chunks[0].page == 3


def test_invalid_overlap_is_rejected():
    with pytest.raises(InvalidParameterError):
        chunk_document(make_doc("text"), 200, 150)
