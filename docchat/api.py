"""FastAPI service: upload PDFs and ask questions about them."""
from __future__ import annotations

import tempfile
from pathlib import Path

import anthropic
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .ingest import get_collection, ingest_pdf
from .rag import answer

app = FastAPI(title="DocChat", description="Chat with your PDFs using RAG and Claude")
collection = get_collection()


class Question(BaseModel):
    question: str
    k: int = 4


@app.post("/documents")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file.filename).name
        path.write_bytes(await file.read())
        chunks = ingest_pdf(path, collection)
    return {"file": file.filename, "chunks_added": chunks, "total_chunks": collection.count()}


@app.post("/ask")
def ask(body: Question):
    if not body.question.strip():
        raise HTTPException(400, "Question is empty.")
    try:
        result = answer(collection, body.question, k=body.k)
    except anthropic.AuthenticationError:
        raise HTTPException(500, "Claude API credentials are missing or invalid.")
    except anthropic.RateLimitError:
        raise HTTPException(429, "Rate limited by the Claude API. Try again shortly.")
    except anthropic.APIConnectionError:
        raise HTTPException(503, "Could not reach the Claude API.")
    return {
        "answer": result.text,
        "sources": [{"n": s.number, "file": s.source, "page": s.page, "excerpt": s.text[:300]}
                    for s in result.sources],
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "index.html").read_text()
