"""FastAPI service: upload documents and ask questions about them."""
from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import anthropic
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .ingest import READERS, UnreadableDocument, delete_document, get_collection, ingest_document, list_documents
from . import rag
from .rag import MissingCredentials, answer, stream_answer

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
STATIC = Path(__file__).parent / "static"
SAMPLE = Path(__file__).parent.parent / "sample_docs" / "leave_policy.pdf"  # a short, fictional HR policy
# Each question costs money, so a public demo can cap questions per day (all visitors together). 0 = no cap.
DAILY_LIMIT = int(os.environ.get("DOCCHAT_DAILY_LIMIT", "0"))
_usage = {"day": None, "count": 0}
_usage_lock = threading.Lock()

app = FastAPI(title="DocChat", description="Chat with your documents using RAG and Claude")
collection = get_collection()


class Turn(BaseModel):
    question: str = Field(max_length=2000)
    answer: str = Field(max_length=20000)


class Question(BaseModel):
    question: str = Field(max_length=2000)
    k: int = Field(default=4, ge=1, le=20)
    history: list[Turn] = Field(default_factory=list, max_length=20)  # earlier turns, for follow-up questions
    file: str | None = Field(default=None, max_length=255)  # search only this document

    def options(self) -> dict:
        return {"k": self.k, "source": self.file,
                "history": [rag.Turn(t.question, t.answer) for t in self.history]}


# Plain `def` endpoints: FastAPI runs them in a worker thread, so indexing a large PDF
# or waiting for Claude does not block other requests.
@app.post("/documents")
def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in READERS:
        raise HTTPException(400, "Please upload a PDF, Word (.docx) or text file.")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is larger than 20 MB.")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_bytes(data)
        try:
            chunks = ingest_document(path, collection)
        except UnreadableDocument as exc:
            raise HTTPException(422, str(exc))
    return {"file": name, "chunks_added": chunks, "total_chunks": collection.count()}


@app.get("/documents")
def documents():
    return [{"file": name, "chunks": count} for name, count in list_documents(collection).items()]


@app.delete("/documents/{name}")
def remove(name: str):
    removed = delete_document(collection, name)
    if not removed:
        raise HTTPException(404, f"{name} is not in the index.")
    return {"file": name, "chunks_removed": removed, "total_chunks": collection.count()}


# Checked in order: the first two are special cases of APIStatusError.
ERRORS = [
    (MissingCredentials, 500, "Claude API credentials are missing or invalid."),
    (anthropic.AuthenticationError, 500, "Claude API credentials are missing or invalid."),
    (anthropic.RateLimitError, 429, "Rate limited by the Claude API. Try again shortly."),
    (anthropic.APIConnectionError, 503, "Could not reach the Claude API."),
    (anthropic.APIStatusError, 502, "The Claude API returned an error. Try again shortly."),
]
KNOWN_ERRORS = tuple(kind for kind, _, _ in ERRORS)


def explain(exc: Exception) -> tuple[int, str]:
    return next((status, detail) for kind, status, detail in ERRORS if isinstance(exc, kind))


def source_json(sources) -> list[dict]:
    return [{"n": s.number, "file": s.source, "page": s.page, "label": s.label, "excerpt": s.text[:300],
             "text": s.text} for s in sources]


def check_question(body: Question) -> None:
    """Reject empty questions, and count this one against the daily limit."""
    if not body.question.strip():
        raise HTTPException(400, "Question is empty.")
    if not DAILY_LIMIT:
        return
    with _usage_lock:
        today = date.today()
        if _usage["day"] != today:
            _usage.update(day=today, count=0)
        if _usage["count"] >= DAILY_LIMIT:
            raise HTTPException(429, "This demo has reached today's question limit. Please try again tomorrow.")
        _usage["count"] += 1


@app.post("/ask")
def ask(body: Question):
    check_question(body)
    try:
        result = answer(collection, body.question, **body.options())
    except KNOWN_ERRORS as exc:
        raise HTTPException(*explain(exc))
    return {"answer": result.text, "mode": result.mode, "invalid_citations": result.invalid_citations,
            "sources": source_json(result.sources)}


def events(body: Question) -> Iterator[str]:
    """One JSON object per line: sources, then pieces of text, then the finished answer (or an error)."""
    try:
        for kind, value in stream_answer(collection, body.question, **body.options()):
            if kind == "sources":
                event = {"type": "sources", "sources": source_json(value)}
            elif kind == "text":
                event = {"type": "text", "text": value}
            else:
                event = {"type": "done", "answer": value.text, "mode": value.mode,
                         "invalid_citations": value.invalid_citations}
            yield json.dumps(event) + "\n"
    except KNOWN_ERRORS as exc:
        yield json.dumps({"type": "error", "detail": explain(exc)[1]}) + "\n"


@app.post("/ask/stream")
def ask_stream(body: Question):
    """Same as /ask, but the answer arrives piece by piece while Claude writes it."""
    check_question(body)
    return StreamingResponse(events(body), media_type="application/x-ndjson")


@app.get("/status")
def status():
    """free: answers are exact quotes and need no API key. claude: Claude writes the answers."""
    return {"mode": rag.current_mode(), "documents": len(list_documents(collection)), "sample": SAMPLE.exists()}


@app.post("/documents/sample")
def add_sample():
    """Index the sample document that ships with the project, so the app can be tried in one click."""
    if not SAMPLE.exists():
        raise HTTPException(404, "The sample document is not installed.")
    chunks = ingest_document(SAMPLE, collection)
    return {"file": SAMPLE.name, "chunks_added": chunks, "total_chunks": collection.count()}


@app.get("/", response_class=HTMLResponse)
def home():
    return (STATIC / "index.html").read_text(encoding="utf-8")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
