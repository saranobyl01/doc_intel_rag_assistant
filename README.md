# DocIntel RAG Assistant

A local Retrieval-Augmented Generation (RAG) assistant that lets you upload documents (PDF, DOCX, TXT, Markdown), ask questions against them, and get cited answers — all running on your own machine via Ollama. No data leaves your machine.

## What it does

- **Upload documents** — PDF, DOCX, TXT, and Markdown files are extracted, cleaned, and chunked.
- **Semantic search** — find the chunks whose meaning is closest to your query.
- **Ask questions** — streamed answers with numbered source citations ([1], [2], …) drawn only from your documents.
- **Background indexing** — upload returns immediately; embedding/chroma indexing runs in the background.
- **Health checks** — `/health` (liveness) and `/health/ready` (readiness incl. Ollama + model availability).

## Stack

| Layer | Technology |
|-------|------------|
| API | FastAPI + Uvicorn |
| Embeddings | Ollama (`nomic-embed-text` by default) |
| LLM | Ollama chat (`qwen2.5:3b` by default) |
| Vector store | ChromaDB (persistent, local) |
| Document parsing | pypdf, python-docx |
| Config | pydantic-settings (`.env`) |
| Tests | pytest + FastAPI TestClient |

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running (`ollama serve`)
- Ollama models pulled:
  ```bash
  ollama pull nomic-embed-text
  ollama pull qwen2.5:3b
  ```

## Quick start

1. Clone the repo and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Copy the example env and adjust as needed:
   ```bash
   copy .env.example .env
   ```

3. Start the API:
   ```bash
   uvicorn app.main:app --reload
   ```

4. Open `http://127.0.0.1:8000/docs` for the interactive API docs, or:
   ```bash
   # Health check
   curl http://127.0.0.1:8000/health

   # Readiness (checks Ollama + models)
   curl http://127.0.0.1:8000/health/ready

   # Upload a document
   curl -X POST http://127.0.0.1:8000/documents -F "file=@sample_docs/product_faq.md"

   # Ask a question (streamed)
   curl -N -X POST http://127.0.0.1:8000/ask/stream -H "Content-Type: application/json" -d '{"question":"What is the warranty?"}'
   ```

## Project layout

```
doc_intel_rag_assistant/
├── app/
│   ├── main.py              # FastAPI app, error handling, router wiring
│   ├── api/routes/          # HTTP routes: ask, documents, health, search
│   ├── core/                # config, dependencies, exceptions, logging
│   ├── models/              # Pydantic schemas (chunk, document, rag, search)
│   └── services/            # business logic
│       ├── chunking.py      # recursive text chunking with section headings
│       ├── cleaning.py      # text normalization, header/footer removal
│       ├── embeddings.py    # Ollama embedder with model prefixes
│       ├── extraction/      # PDF, DOCX, TXT/Markdown text extractors
│       ├── ingestion.py     # upload handling, size/type validation
│       ├── indexing.py      # clean → chunk → embed → store pipeline
│       ├── index_jobs.py    # background indexing status tracker
│       ├── llm.py           # Ollama chat client (streaming)
│       ├── prompts.py       # system prompt + source formatting
│       ├── retrieval.py     # semantic search with score gate + context budget
│       ├── rag.py           # orchestrate retrieve → LLM → cited answer
│       ├── vector_store.py  # ChromaDB wrapper (cosine similarity)
│       └── document_store.py# JSON persistence for extracted documents
├── scripts/                 # CLI helpers (ask, index_all, inspect_chunks, …)
├── tests/                   # pytest suite (fakes for embedder + LLM)
├── sample_docs/             # sample PDF, DOCX, TXT, MD files
├── .env.example             # configuration template
├── requirements.txt         # runtime dependencies
├── requirements-dev.txt     # test + lint dependencies
└── README.md
```

## Configuration

Copy `.env.example` to `.env` and tweak:

| Setting | Default | Meaning |
|---------|---------|---------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model name |
| `LLM_MODEL` | `qwen2.5:3b` | Chat model name |
| `CHUNK_SIZE_CHARS` | `1000` | Max chars per chunk |
| `CHUNK_OVERLAP_CHARS` | `150` | Overlap between neighbouring chunks |
| `RAG_TOP_K` | `4` | Chunks retrieved per question |
| `RAG_MIN_SCORE` | `0.62` | Relevance threshold (cosine similarity) |
| `RAG_MAX_CONTEXT_CHARS` | `4000` | Context budget passed to the LLM |
| `MAX_UPLOAD_MB` | `20` | Max upload file size |
| `LOG_LEVEL` | `INFO` | Logging level |

## API endpoints

- `GET /health` — liveness check.
- `GET /health/ready` — readiness: Ollama reachable, LLM + embedding models installed.
- `POST /documents` — upload a file (optionally index in background).
- `GET /documents` — list uploaded documents with indexing status.
- `GET /documents/{doc_id}` — full extracted text of a document.
- `GET /documents/{doc_id}/chunks` — preview how a document would be chunked.
- `POST /documents/{doc_id}/index` — index a document synchronously.
- `DELETE /documents/{doc_id}/index` — remove a document from the vector index.
- `DELETE /documents/{doc_id}` — delete a document completely.
- `POST /search` — semantic search over indexed chunks.
- `POST /ask` — ask a question, wait for the full answer.
- `POST /ask/stream` — ask a question, stream the answer as Server-Sent Events.

## Scripts

In the `scripts/` directory:

- `ask.py` — CLI: ask a question against your indexed docs.
- `index_all.py` — index every document already in the store.
- `inspect_chunks.py` — show how a file gets chunked (good for tuning sizes).
- `debug_retrieval.py` — show raw retrieval results, ignoring the threshold.
- `calibrate_scores.py` — suggest a `RAG_MIN_SCORE` from on/off-topic questions.
- `embedding_experiment.py` — compare cosine similarity between sentences.
- `stream_client.py` — stream an answer from a running server.
- `make_sample_docs.py` — regenerate the sample PDF/DOCX files.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

Tests use fakes for the embedder and LLM, so no Ollama instance is required.

## Design notes

- **Citations only from your documents.** The system prompt forbids outside knowledge; if nothing relevant is found, the LLM is never called and a canned "I couldn't find that" reply is returned.
- **Safe text cleaning.** Removing real content is treated as worse than leaving a little noise; repeated headers/footers and page numbers are stripped only when they recur across pages.
- **One document indexed at a time.** A lock prevents parallel embedding jobs from contending on a 4-core CPU.
- **Per-model Chroma collections.** Vectors from different embedding models never mix (collection name is derived from the model slug).
- **Failed embedding never wipes the previous index.** `replace_document` deletes old chunks only after new vectors are ready.
