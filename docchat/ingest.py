"""Load PDFs, split them into overlapping chunks, and store them in a Chroma vector database."""
from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PyPdfError

COLLECTION = "docchat"
DEFAULT_DB_DIR = Path(".chroma")


class UnreadablePDF(ValueError):
    """The file is not a valid PDF, is password protected, or has no text to index."""


@dataclass
class Chunk:
    text: str
    source: str  # file name
    page: int    # 1-based page number

    @property
    def id(self) -> str:
        digest = hashlib.sha256(f"{self.source}|{self.page}|{self.text}".encode()).hexdigest()
        return digest[:24]


def read_pdf(path: Path) -> list[tuple[int, str]]:
    """Return (page_number, text) for every page that has text."""
    pages = []
    try:
        for number, page in enumerate(PdfReader(str(path)).pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((number, text))
    except PyPdfError as exc:
        raise UnreadablePDF(f"{path.name} could not be read. It may be damaged or password protected.") from exc
    if not pages:
        raise UnreadablePDF(f"{path.name} has no text. Scanned PDFs need OCR first.")
    return pages


def split_pages(pages: list[tuple[int, str]], source: str,
                chunk_size: int = 800, chunk_overlap: int = 120) -> list[Chunk]:
    """Split each page into overlapping chunks, keeping the page number for citations."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [Chunk(text=piece, source=source, page=number)
            for number, text in pages
            for piece in splitter.split_text(text)]


def get_collection(db_dir: Path | None = DEFAULT_DB_DIR):
    """Open (or create) the Chroma collection. db_dir=None gives an in-memory store for tests.

    Chroma's default embedding function (all-MiniLM-L6-v2, run locally with ONNX) turns
    each chunk into a vector, so no embedding API key is needed.
    """
    client = chromadb.EphemeralClient() if db_dir is None else chromadb.PersistentClient(path=str(db_dir))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def add_chunks(collection, chunks: list[Chunk]) -> int:
    """Store chunks; re-adding the same chunk is a no-op because ids are content hashes."""
    if not chunks:
        return 0
    collection.upsert(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[{"source": c.source, "page": c.page} for c in chunks],
    )
    return len(chunks)


def ingest_pdf(path: Path, collection) -> int:
    """Index one PDF and return how many chunks it has.

    If a file with the same name was indexed before, chunks that are no longer in it are removed,
    so an updated document never leaves outdated answers behind.
    """
    chunks = split_pages(read_pdf(path), source=path.name)
    old_ids = set(collection.get(where={"source": path.name}, include=[])["ids"])
    added = add_chunks(collection, chunks)
    stale = old_ids - {c.id for c in chunks}
    if stale:
        collection.delete(ids=list(stale))
    return added


def list_documents(collection) -> dict[str, int]:
    """Return {file name: number of chunks} for everything in the collection."""
    metadatas = collection.get(include=["metadatas"])["metadatas"]
    return dict(sorted(Counter(m["source"] for m in metadatas).items()))


def delete_document(collection, name: str) -> int:
    """Remove every chunk of one file. Returns how many were removed."""
    ids = collection.get(where={"source": name}, include=[])["ids"]
    if ids:
        collection.delete(ids=ids)
    return len(ids)
