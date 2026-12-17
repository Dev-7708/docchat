"""Keyword search (BM25) and hybrid ranking. Used only in the evaluation: both were tested and rejected."""
import math
import re
from collections import Counter


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_ranking(question: str, passages: list[str], k1: float = 1.5, b: float = 0.75) -> list[int]:
    """Return positions of passages that share words with the question, best first."""
    docs = [Counter(_words(p)) for p in passages]
    lengths = [sum(d.values()) for d in docs]
    average = sum(lengths) / len(lengths)
    scores = [0.0] * len(docs)
    for word in set(_words(question)):
        containing = sum(word in d for d in docs)
        idf = math.log(1 + (len(docs) - containing + 0.5) / (containing + 0.5))
        for i, d in enumerate(docs):
            scores[i] += idf * d[word] * (k1 + 1) / (d[word] + k1 * (1 - b + b * lengths[i] / average))
    return [i for i in sorted(range(len(docs)), key=lambda i: -scores[i]) if scores[i] > 0]


def fuse(*rankings: list[int]) -> list[int]:
    """Reciprocal rank fusion: combine rankings using positions only, so scores need no scaling."""
    scores: Counter[int] = Counter()
    for ranking in rankings:
        for position, item in enumerate(ranking, start=1):
            scores[item] += 1 / (60 + position)
    return [item for item, _ in scores.most_common()]
