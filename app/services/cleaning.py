"""Turn raw extractor output into tidy text.

Rule of thumb: every rule here must be SAFE. Removing real content is worse
than leaving a little noise.
"""

import re
import unicodedata
from collections import Counter

from app.models.documents import TextBlock

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# letter + hyphen + line break + lowercase letter  ->  a word split across lines
_HYPHEN_LINE_BREAK = re.compile(r"(\w)-\n[ \t]*([a-z])")
# 2+ spaces/tabs that follow text (leading indentation is left alone)
_INNER_SPACES = re.compile(r"(?<=\S)[ \t]{2,}")
_BLANK_RUNS = re.compile(r"\n{3,}")
# "3", "- 3 -", "Page 3", "Page 3 of 10"
_PAGE_NUMBER_LINE = re.compile(
    r"^\s*(?:page\s+)?[-–—]?\s*\d{1,4}\s*(?:of\s+\d{1,4})?\s*[-–—]?\s*$", re.IGNORECASE
)
_SENTENCE_END = (".", "!", "?", ":", ";", '"', "”")


def clean_text(text: str, unwrap: bool = False) -> str:
    """Clean one string. `unwrap=True` also re-joins hard-wrapped lines."""
    text = unicodedata.normalize("NFKC", text)  # ligatures -> letters, nbsp -> space
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _HYPHEN_LINE_BREAK.sub(r"\1\2", text)  # must run BEFORE unwrapping
    lines = [_INNER_SPACES.sub(" ", line).rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    if unwrap:
        text = _unwrap_lines(text)
    return _BLANK_RUNS.sub("\n\n", text).strip()


def _continues(previous: str, current: str) -> bool:
    """Heuristic: a line that doesn't end a sentence and is followed by a
    lowercase-starting line is probably the same sentence, wrapped."""
    return (
        not previous.rstrip().endswith(_SENTENCE_END) and current.lstrip()[:1].islower()
    )


def _unwrap_lines(text: str) -> str:
    out: list[str] = []
    for line in text.split("\n"):
        if out and out[-1].strip() and line.strip() and _continues(out[-1], line):
            out[-1] = out[-1].rstrip() + " " + line.lstrip()
        else:
            out.append(line)
    return "\n".join(out)


def _signature(line: str) -> str:
    """Lowercase and replace digits with '#', so 'Page 3 of 10' == 'Page 4 of 10'."""
    return re.sub(r"\d+", "#", line.strip().lower())


def _edge_indexes(lines: list[str], n: int) -> set[int]:
    """Indexes of the first n and last n non-empty lines (where headers/footers live)."""
    filled = [i for i, line in enumerate(lines) if line.strip()]
    return set(filled[:n] + filled[-n:])


def remove_repeated_edges(
    blocks: list[TextBlock],
    edge_lines: int = 2,
    min_pages: int = 3,
    threshold: float = 0.5,
) -> list[TextBlock]:
    """Drop headers/footers: lines at the top/bottom of pages that repeat on
    at least `threshold` of the pages. Also drops lone page-number lines there."""
    paged = [b for b in blocks if b.page is not None]
    repeated: set[str] = set()
    if (
        len(paged) >= min_pages
    ):  # with fewer pages we can't tell repetition from coincidence
        counts: Counter[str] = Counter()
        for block in paged:
            lines = block.text.split("\n")
            counts.update(
                {_signature(lines[i]) for i in _edge_indexes(lines, edge_lines)}
            )
        repeated = {sig for sig, c in counts.items() if c / len(paged) >= threshold}

    cleaned: list[TextBlock] = []
    for block in blocks:
        if block.page is None:
            cleaned.append(block)
            continue
        lines = block.text.split("\n")
        edges = _edge_indexes(lines, edge_lines)
        kept = [
            line
            for i, line in enumerate(lines)
            if not (
                i in edges
                and (_signature(line) in repeated or _PAGE_NUMBER_LINE.match(line))
            )
        ]
        text = "\n".join(kept).strip()
        if text:
            cleaned.append(block.model_copy(update={"text": text}))
    return cleaned


def clean_blocks(blocks: list[TextBlock], file_type: str) -> list[TextBlock]:
    blocks = remove_repeated_edges(
        blocks
    )  # needs the original line structure, so it goes first
    unwrap = file_type in {
        "pdf",
        "txt",
    }  # Markdown/DOCX line breaks are usually intentional
    result = []
    for block in blocks:
        text = clean_text(block.text, unwrap=unwrap)
        if text:
            result.append(block.model_copy(update={"text": text}))
    return result
