"""Optional OCR for scanned PDF pages. Install it with: pip install -r requirements-ocr.txt

Pages are rendered to images with pypdfium2 and read with RapidOCR, which runs locally with ONNX.
It takes about 2 seconds per page on a laptop, so only pages without a text layer are sent here.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

MAX_PAGES = 50  # per file, to keep uploads from running for many minutes


def available() -> bool:
    return all(find_spec(name) is not None for name in ("rapidocr_onnxruntime", "pypdfium2"))


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def read_pages(path: Path, numbers: list[int]) -> list[tuple[int, str]]:
    """Return (page_number, text) for the given 1-based pages of a PDF, skipping pages with no text."""
    import pypdfium2
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        pages = []
        for number in numbers[:MAX_PAGES]:
            lines, _ = _engine()(pdf[number - 1].render(scale=2).to_numpy())
            text = "\n".join(line[1] for line in lines or []).strip()
            if text:
                pages.append((number, text))
        return pages
    finally:
        pdf.close()
