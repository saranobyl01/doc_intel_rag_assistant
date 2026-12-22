import argparse
from pathlib import Path
from uuid import uuid4

from app.models.documents import ExtractedDocument
from app.services.chunking import chunk_document
from app.services.extraction import extract_blocks


def main() -> None:
    parser = argparse.ArgumentParser(description="Show how a file gets chunked.")
    parser.add_argument("file")
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=150)
    args = parser.parse_args()

    path = Path(args.file)
    doc = ExtractedDocument(
        doc_id=str(uuid4()),
        filename=path.name,
        file_type=path.suffix.lstrip(".").lower(),
        size_bytes=path.stat().st_size,
        blocks=extract_blocks(path),
    )
    chunks = chunk_document(doc, args.size, args.overlap)
    print(f"\n{len(chunks)} chunk(s)\n")
    for c in chunks:
        where = f"page {c.page}" if c.page else "no page"
        print(
            f"--- chunk {c.chunk_index} | {c.char_count} chars | {where} | section: {c.section} ---"
        )
        print(c.text, "\n")


if __name__ == "__main__":
    main()
