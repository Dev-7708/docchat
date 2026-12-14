# DocChat: chat with your PDFs (RAG + Claude)

Upload PDF documents and ask questions in plain English. DocChat finds the most relevant
passages with semantic search and has Claude answer **only from those passages**, citing the
file and page for every claim. If the answer is not in the documents, it says so instead of guessing.

## How it works

```
PDF ──► pypdf (text per page) ──► LangChain text splitter (800-char chunks, 120 overlap)
    ──► ChromaDB (local embeddings: all-MiniLM-L6-v2) ──► vector store on disk

Question ──► embed ──► top-k similar chunks ──► numbered sources + question ──► Claude ──► cited answer
```

- **Retrieval:** ChromaDB with cosine similarity; chunk ids are content hashes, so re-ingesting a file never duplicates it.
- **Generation:** the Anthropic Python SDK. The system prompt restricts answers to the sources and requires `[n]` citations.
- **Grounding:** each answer returns its sources with file, page and similarity distance, so every claim can be checked.
- **Interfaces:** a FastAPI service (`POST /documents`, `POST /ask`), a small web page, and a CLI.

## Tech stack

Python · RAG · LangChain (text splitters) · ChromaDB (vector database, embeddings) · Anthropic Claude API · FastAPI · pypdf · pytest

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ant auth login        # or: export ANTHROPIC_API_KEY=...
```

## Use

```bash
python sample_docs/make_sample.py                      # builds a sample HR policy PDF
python -m docchat ingest sample_docs/leave_policy.pdf
python -m docchat ask "What is the notice period if I resign?"
python -m docchat serve                                # web app at http://127.0.0.1:8000
```

Settings: `DOCCHAT_MODEL` (default `claude-opus-5-5`; `claude-haiku-5-5` is cheaper) and `DOCCHAT_EFFORT` (default `low`).

## Tests

```bash
pytest
```

The tests use a fake Claude client, so they run offline and free. They cover chunking, de-duplication,
retrieval accuracy, prompt construction, refusals, real PDF ingestion and the HTTP API.
