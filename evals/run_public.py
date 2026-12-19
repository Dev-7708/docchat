"""Test search on a real document: the U.S. Constitution as printed by Congress (85 pages, public domain).

    python -m evals.run_public

The PDF (4 MB) is downloaded once from govinfo.gov. No API key is needed.

Each question in public_questions.json lists the pages that hold the answer and a quote that proves it;
the quotes are checked against the PDF before anything is measured. Pages 39-85 are an alphabetical
index that repeats every clause in short form, so the test is run with and without it.
"""
import json
import tempfile
import urllib.request
from pathlib import Path

from docchat.ingest import add_chunks, get_collection, read_pdf, split_pages
from docchat.rag import retrieve

from .run_retrieval import DEFAULT_CHUNKS, TOP_K, table

HERE = Path(__file__).parent
URL = "https://www.govinfo.gov/content/pkg/CDOC-110hdoc50/pdf/CDOC-110hdoc50.pdf"
PDF = HERE / ".cache" / "constitution.pdf"
INDEX_STARTS = 39  # first page of the alphabetical index


def letters(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def check_labels(pages: list[tuple[int, str]], questions: list[dict]) -> None:
    """Make sure every quote really is on one of the pages its question lists."""
    text = {number: letters(page) for number, page in pages}
    for q in questions:
        for quote in q["evidence"]:
            assert any(letters(quote) in text[p] for p in q["pages"]), f"quote not found: {quote!r}"


def first_correct_rank(found: list[int], correct: list[int]) -> int | None:
    return next((rank for rank, page in enumerate(found, start=1) if page in correct), None)


def evaluate(pages, questions, rerank: bool) -> list[int | None]:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as db:
        collection = get_collection(Path(db))
        add_chunks(collection, split_pages(pages, "constitution.pdf", *DEFAULT_CHUNKS))
        return [first_correct_rank([s.page for s in retrieve(collection, q["question"], k=TOP_K, rerank=rerank)],
                                   q["pages"]) for q in questions]


def main() -> None:
    if not PDF.exists():
        PDF.parent.mkdir(exist_ok=True)
        print("Downloading", URL)
        urllib.request.urlretrieve(URL, PDF)
    pages = read_pdf(PDF)
    questions = json.loads((HERE / "public_questions.json").read_text(encoding="utf-8"))
    check_labels(pages, questions)
    print(f"{len(questions)} questions, {len(pages)} pages with text\n")

    for name, subset in (("Whole document", pages), ("Without the index", [p for p in pages if p[0] < INDEX_STARTS])):
        results = {"vector": evaluate(subset, questions, rerank=False),
                   "vector + reranker": evaluate(subset, questions, rerank=True)}
        print(f"## {name} ({len(subset)} pages)\n")
        table(list(results.items()), "Search method")
        print("\nNot in the top 5 with the reranker:")
        for q, rank in zip(questions, results["vector + reranker"]):
            if rank is None:
                print(f"  {q['question']}")
        print()


if __name__ == "__main__":
    main()
