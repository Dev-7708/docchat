"""FastAPI service: upload PDFs and ask questions about them."""
from __future__ import annotations

import tempfile
from pathlib import Path

import anthropic
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .ingest import UnreadablePDF, get_collection, ingest_pdf, list_documents
from .rag import MissingCredentials, answer

MAX_UPLOAD_BYTES = 20 * 1024 * 1024

app = FastAPI(title="DocChat", description="Chat with your PDFs using RAG and Claude")
collection = get_collection()


class Question(BaseModel):
    question: str = Field(max_length=2000)
    k: int = Field(default=4, ge=1, le=20)


# Plain `def` endpoints: FastAPI runs them in a worker thread, so indexing a large PDF
# or waiting for Claude does not block other requests.
@app.post("/documents")
def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The PDF is larger than 20 MB.")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_bytes(data)
        try:
            chunks = ingest_pdf(path, collection)
        except UnreadablePDF as exc:
            raise HTTPException(422, str(exc))
    return {"file": name, "chunks_added": chunks, "total_chunks": collection.count()}


@app.get("/documents")
def documents():
    return [{"file": name, "chunks": count} for name, count in list_documents(collection).items()]


@app.post("/ask")
def ask(body: Question):
    if not body.question.strip():
        raise HTTPException(400, "Question is empty.")
    try:
        result = answer(collection, body.question, k=body.k)
    except (MissingCredentials, anthropic.AuthenticationError):
        raise HTTPException(500, "Claude API credentials are missing or invalid.")
    except anthropic.RateLimitError:
        raise HTTPException(429, "Rate limited by the Claude API. Try again shortly.")
    except anthropic.APIConnectionError:
        raise HTTPException(503, "Could not reach the Claude API.")
    except anthropic.APIStatusError:
        raise HTTPException(502, "The Claude API returned an error. Try again shortly.")
    return {
        "answer": result.text,
        "invalid_citations": result.invalid_citations,
        "sources": [{"n": s.number, "file": s.source, "page": s.page, "excerpt": s.text[:300]}
                    for s in result.sources],
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
