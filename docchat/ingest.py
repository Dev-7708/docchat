"""Load PDFs, split them into overlapping chunks, and store them in a Chroma vector database."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

COLLECTION = "docchat"
DEFAULT_DB_DIR = Path(".chroma")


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
    reader = PdfReader(str(path))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((number, text))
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
    """Read one PDF and add its chunks to the collection. Returns how many chunks were stored."""
    chunks = split_pages(read_pdf(path), source=path.name)
    return add_chunks(collection, chunks)
