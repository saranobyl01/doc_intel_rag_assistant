from app.models.documents import TextBlock
from app.services.cleaning import clean_text, remove_repeated_edges


def test_fixes_hyphenated_line_break():
    assert clean_text("inter-\nnational trade") == "international trade"


def test_keeps_hyphen_before_capital_letter():
    assert clean_text("North-\nAmerica") == "North-\nAmerica"


def test_normalizes_ligatures_and_spaces():
    assert clean_text("o\ufb03ce   hours") == "office hours"


def test_unwraps_hard_wrapped_lines():
    text = (
        "The launch moves because the\npayment system needs testing.\n\nNew paragraph."
    )
    expected = (
        "The launch moves because the payment system needs testing.\n\nNew paragraph."
    )
    assert clean_text(text, unwrap=True) == expected


def test_does_not_unwrap_lists():
    text = "Items:\n- apples\n- pears"
    assert clean_text(text, unwrap=True) == text


def test_removes_repeated_headers_and_page_numbers():
    bodies = [
        "Revenue grew strongly",
        "Costs fell sharply",
        "Hiring paused",
        "Outlook is positive",
    ]
    blocks = [
        TextBlock(page=i, text=f"ACME CONFIDENTIAL\n{bodies[i - 1]}\nPage {i} of 4")
        for i in range(1, 5)
    ]
    cleaned = remove_repeated_edges(blocks)
    assert len(cleaned) == 4
    for block, body in zip(cleaned, bodies):
        assert body in block.text
        assert "ACME CONFIDENTIAL" not in block.text
        assert "of 4" not in block.text


def test_short_documents_keep_their_headers():
    # With only 2 pages we can't tell a header from a coincidence, so we leave it.
    blocks = [
        TextBlock(page=i, text=f"ACME CONFIDENTIAL\nUnique text {i}") for i in (1, 2)
    ]
    assert "ACME CONFIDENTIAL" in remove_repeated_edges(blocks)[0].text
