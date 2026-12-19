"""Second search step: a cross-encoder re-scores the passages found by vector search.

Vector search compares two separately made embeddings, which is fast but approximate. A cross-encoder
reads the question and a passage together, which is slower but judges relevance better, so it is used
only on the few best candidates. It runs locally with ONNX.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
CACHE_DIR = Path.home() / ".cache" / "docchat"


@lru_cache(maxsize=1)
def _encoder():
    from fastembed.rerank.cross_encoder import TextCrossEncoder  # imported late: only needed for searching
    return TextCrossEncoder(MODEL, cache_dir=str(CACHE_DIR))


def best_first(question: str, passages: list[str]) -> list[int]:
    """Return the positions of the passages, most relevant first."""
    relevance = scores(question, passages)
    return sorted(range(len(passages)), key=lambda i: -relevance[i])


def scores(question: str, passages: list[str]) -> list[float]:
    """Relevance of each passage to the question. Higher is better; values below about -5 are weak matches."""
    return [float(score) for score in _encoder().rerank(question, passages)]
