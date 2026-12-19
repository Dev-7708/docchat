"""Load documents, split them into overlapping chunks, and store them in a Chroma vector database."""
from __future__ import annotations

import hashlib
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from . import ocr

COLLECTION = "docchat"

DEFAULT_DB_DIR = Path(os.environ.get("DOCCHAT_DB_DIR", ".chroma"))


class UnreadableDocument(ValueError):
    """The file is damaged, password protected, of an unsupported type, or has no text to index."""


@dataclass
class Chunk:
    text: str
    source: str  # file name
    page: int    # 1-based page number; 0 for file types without pages (Word, text)

    @property
    def id(self) -> str:
        digest = hashlib.sha256(f"{self.source}|{self.page}|{self.text}".encode()).hexdigest()
        return digest[:24]


def read_pdf(path: Path) -> list[tuple[int, str]]:
    """Return (page_number, text) for every page that has text."""
    pages, without_text = [], []
    try:
        for number, page in enumerate(PdfReader(str(path)).pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((number, text))
            else:
                without_text.append(number)
    except PyPdfError as exc:
        raise UnreadableDocument(f"{path.name} could not be read. It may be damaged or password protected.") from exc
    if without_text and ocr.available():  # scanned pages are images, so read them with OCR
        pages = sorted(pages + ocr.read_pages(path, without_text))
    if not pages:
        hint = "" if ocr.available() else " If it is a scan, install OCR: pip install -r requirements-ocr.txt"
        raise UnreadableDocument(f"{path.name} has no text.{hint}")
    return pages


def read_docx(path: Path) -> list[tuple[int, str]]:
    """Return the text of a Word file, including tables. Word files store no page numbers, so page is 0."""
    from docx import Document  # imported late: only needed for Word files
    from docx.opc.exceptions import PackageNotFoundError
    try:
        document = Document(str(path))
    except (PackageNotFoundError, KeyError, ValueError, OSError) as exc:
        raise UnreadableDocument(f"{path.name} could not be read. It may be damaged.") from exc
    lines = [p.text for p in document.paragraphs]
    for table in document.tables:
        lines += [" | ".join(cell.text for cell in row.cells) for row in table.rows]
    return [(0, "\n".join(line for line in lines if line.strip()))]


def read_text(path: Path) -> list[tuple[int, str]]:
    try:
        return [(0, path.read_text(encoding="utf-8").strip())]
    except UnicodeDecodeError as exc:
        raise UnreadableDocument(f"{path.name} is not UTF-8 text.") from exc


READERS = {".pdf": read_pdf, ".docx": read_docx, ".txt": read_text, ".md": read_text}


def read_document(path: Path) -> list[tuple[int, str]]:
    """Return (page_number, text) pairs for any supported file type."""
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise UnreadableDocument(f"{path.name}: only {', '.join(sorted(READERS))} files are supported.")
    pages = [(number, text) for number, text in reader(path) if text]
    if not pages:
        raise UnreadableDocument(f"{path.name} has no text.")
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


def ingest_document(path: Path, collection) -> int:
    """Index one file and return how many chunks it has.

    If a file with the same name was indexed before, chunks that are no longer in it are removed,
    so an updated document never leaves outdated answers behind.
    """
    chunks = split_pages(read_document(path), source=path.name)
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
