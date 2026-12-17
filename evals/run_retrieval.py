"""Measure retrieval quality on a labelled question set. Runs locally; no API key needed.

    python -m evals.run_retrieval

hit@k: share of questions whose correct page is among the top k chunks.
MRR:   mean of 1/rank of the first correct chunk within the top 5 (1.0 = always ranked first).
"""
import json
import tempfile
from pathlib import Path

from docchat.ingest import add_chunks, get_collection, read_pdf, split_pages
from docchat.rag import retrieve

from .make_handbook import build

HERE = Path(__file__).parent
TOP_K = 5
SETTINGS = [(200, 30), (400, 60), (800, 120)]  # (chunk size, overlap) in characters


def first_correct_rank(pages: list[int], expected: int) -> int | None:
    return pages.index(expected) + 1 if expected in pages else None


def summarise(ranks: list[int | None]) -> dict[str, float]:
    total = len(ranks)
    scores = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) / total for k in (1, 3, 5)}
    scores["mrr"] = sum(1 / r for r in ranks if r) / total
    return scores


def evaluate(pages, questions, size: int, overlap: int):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as db:
        collection = get_collection(Path(db))
        chunks = add_chunks(collection, split_pages(pages, "handbook.pdf", size, overlap))
        ranks = [first_correct_rank([s.page for s in retrieve(collection, q["question"], k=TOP_K)], q["page"])
                 for q in questions]
    return chunks, ranks


def main() -> None:
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        pages = read_pdf(build(Path(tmp) / "handbook.pdf"))
    print(f"{len(questions)} questions, {len(pages)} pages\n")
    print("| Chunk size | Overlap | Chunks | hit@1 | hit@3 | hit@5 | MRR |")
    print("|---|---|---|---|---|---|---|")
    misses = {}
    for size, overlap in SETTINGS:
        chunks, ranks = evaluate(pages, questions, size, overlap)
        s = summarise(ranks)
        print(f"| {size} | {overlap} | {chunks} | {s['hit@1']:.0%} | {s['hit@3']:.0%} | {s['hit@5']:.0%} | {s['mrr']:.2f} |")
        misses[size] = [(q["question"], r) for q, r in zip(questions, ranks) if r != 1]
    for size, items in misses.items():
        print(f"\nNot ranked first at chunk size {size}:")
        for question, rank in items:
            print(f"  rank {rank or f'>{TOP_K}'}: {question}")


if __name__ == "__main__":
    main()
