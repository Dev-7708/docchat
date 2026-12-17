"""Compare search methods on labelled questions. Runs locally; no API key needed.

    python -m evals.run_retrieval

Settings were chosen on questions.json only. questions_heldout.json was written before any method was
compared and is used to check that the choice also works on unseen questions.

hit@k: share of questions whose correct page is among the top k chunks.
MRR:   mean of 1/rank of the first correct chunk within the top 5 (1.0 = always ranked first).
"""
import json
import tempfile
from pathlib import Path

from docchat.ingest import add_chunks, get_collection, read_pdf, split_pages
from docchat.rag import retrieve

from .keyword import bm25_ranking, fuse
from .make_handbook import build

HERE = Path(__file__).parent
TOP_K = 5
DEFAULT_CHUNKS = (800, 120)  # (chunk size, overlap) in characters
CHUNK_SETTINGS = [(200, 30), (400, 60), DEFAULT_CHUNKS]
METHODS = ["keyword (BM25)", "hybrid", "vector", "vector + reranker"]


def load_questions(name: str) -> list[dict]:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def first_correct_rank(pages: list[int], expected: int) -> int | None:
    return pages.index(expected) + 1 if expected in pages else None


def summarise(ranks: list[int | None]) -> dict[str, float]:
    total = len(ranks)
    scores = {f"hit@{k}": sum(r is not None and r <= k for r in ranks) / total for k in (1, 3, 5)}
    scores["mrr"] = sum(1 / r for r in ranks if r) / total
    return scores


def search(collection, chunks, question: str, method: str) -> list[int]:
    """Return the page numbers of the top chunks for one question."""
    if method.startswith("vector"):
        return [s.page for s in retrieve(collection, question, k=TOP_K, rerank="reranker" in method)]
    ranking = bm25_ranking(question, [c.text for c in chunks])
    if method == "hybrid":
        position = {c.id: i for i, c in enumerate(chunks)}
        ids = collection.query(query_texts=[question], n_results=len(chunks))["ids"][0]
        ranking = fuse([position[i] for i in ids][:20], ranking[:20])
    return [chunks[i].page for i in ranking[:TOP_K]]


def evaluate(pages, questions, method="vector + reranker", chunking=DEFAULT_CHUNKS) -> list[int | None]:
    """Return the rank of the correct page for each question (None if it is not in the top results)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as db:
        collection = get_collection(Path(db))
        chunks = split_pages(pages, "handbook.pdf", *chunking)
        add_chunks(collection, chunks)
        return [first_correct_rank(search(collection, chunks, q["question"], method), q["page"])
                for q in questions]


def table(rows: list[tuple[str, list[int | None]]], first_column: str) -> None:
    print(f"| {first_column} | hit@1 | hit@3 | hit@5 | MRR |\n|---|---|---|---|---|")
    for label, ranks in rows:
        s = summarise(ranks)
        print(f"| {label} | {s['hit@1']:.0%} | {s['hit@3']:.0%} | {s['hit@5']:.0%} | {s['mrr']:.2f} |")


def main() -> None:
    tuning, heldout = load_questions("questions.json"), load_questions("questions_heldout.json")
    with tempfile.TemporaryDirectory() as tmp:
        pages = read_pdf(build(Path(tmp) / "handbook.pdf"))

    for name, questions in (("Tuning questions", tuning), ("Held-out questions", heldout)):
        results = {m: evaluate(pages, questions, m) for m in METHODS}
        print(f"\n## {name} ({len(questions)})\n")
        table(list(results.items()), "Search method")
        print("\nNot ranked first with the reranker:")
        for q, rank in zip(questions, results["vector + reranker"]):
            if rank != 1:
                print(f"  rank {rank or f'>{TOP_K}'}: {q['question']}")

    print("\n## Chunk size (tuning questions, vector + reranker)\n")
    table([(f"{size} / {overlap}", evaluate(pages, tuning, chunking=(size, overlap)))
           for size, overlap in CHUNK_SETTINGS], "Size / overlap")


if __name__ == "__main__":
    main()
