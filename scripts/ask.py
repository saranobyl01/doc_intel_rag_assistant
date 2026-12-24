import argparse

from app.core.config import get_settings
from app.core.dependencies import get_embedder, get_llm, get_vector_store
from app.core.logging import setup_logging
from app.services.rag import answer_stream


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask a question about your indexed documents."
    )
    parser.add_argument("question")
    parser.add_argument("--doc-id")
    parser.add_argument("--top-k", type=int)
    parser.add_argument(
        "--show-prompt-sources",
        action="store_true",
        help="print retrieved chunks first",
    )
    args = parser.parse_args()

    settings = get_settings()
    setup_logging("WARNING")  # keep the terminal clean

    sources, cited, timings = [], [], {}
    print()
    for event in answer_stream(
        args.question,
        settings,
        get_embedder(),
        get_vector_store(),
        get_llm(),
        args.top_k,
        args.doc_id,
    ):
        if event["type"] == "sources":
            sources = event["sources"]
            if args.show_prompt_sources:
                for s in sources:
                    print(
                        f"[retrieved {s.n}] score={s.score} {s.filename} | {s.section}\n  {s.text[:200]!r}\n"
                    )
        elif event["type"] == "token":
            print(event["text"], end="", flush=True)
        else:
            cited, timings = event["cited"], event["timings_ms"]

    print("\n\nSources:")
    if not sources:
        print("  (none above the relevance threshold)")
    for s in sources:
        mark = "cited" if s.n in cited else "retrieved, not cited"
        where = " | ".join(
            str(x)
            for x in (s.filename, f"page {s.page}" if s.page else None, s.section)
            if x
        )
        print(f"  [{s.n}] {where}  (score {s.score}, {mark})")
    print(f"\nTimings (ms): {timings}")


if __name__ == "__main__":
    main()
