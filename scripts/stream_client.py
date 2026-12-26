import argparse
import json

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask the running server a question and stream the answer."
    )
    parser.add_argument("question")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--doc-id")
    args = parser.parse_args()

    body = {"question": args.question}
    if args.doc_id:
        body["doc_id"] = args.doc_id

    event, sources, done = None, [], {}
    timeout = httpx.Timeout(10.0, read=300.0)
    print()
    with httpx.stream(
        "POST", f"{args.url}/ask/stream", json=body, timeout=timeout
    ) as response:
        if response.is_error:
            response.read()
            print("Request failed:", response.text)
            return
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data = json.loads(line[len("data:") :].strip())
                if event == "sources":
                    sources = data["sources"]
                elif event == "token":
                    print(data["text"], end="", flush=True)
                elif event == "done":
                    done = data
                elif event == "error":
                    print(f"\n[error: {data['code']}] {data['message']}")

    print("\n\nSources:")
    for s in sources:
        mark = "cited" if s["n"] in done.get("cited", []) else "not cited"
        print(
            f"  [{s['n']}] {s['filename']} | {s.get('section')} (score {s['score']}, {mark})"
        )
    print(f"\nTimings (ms): {done.get('timings_ms')}")


if __name__ == "__main__":
    main()
