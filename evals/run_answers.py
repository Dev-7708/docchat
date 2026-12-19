"""Score full answers, not just the search.

    python -m evals.run_answers          # Claude: needs an API key and makes 16 small, paid API calls
    python -m evals.run_answers --free   # free mode: quoted sentences, no API key

Each answerable question is checked for the right facts, a citation of the right page, and no citations
to sources that don't exist. Four questions have no answer in the handbook, so the model should say so.
These are simple rule-based checks: they can miss a wrong statement that sits next to a correct fact.
"""
import json
import re
import sys
import tempfile
from pathlib import Path

from docchat.ingest import get_collection, ingest_document
from docchat import rag
from docchat.rag import MODEL, Answer, MissingCredentials, answer

from .make_handbook import build

CASES = Path(__file__).with_name("answers.json")


def declined(text: str) -> bool:
    return "couldn't find that in the documents" in text.replace("’", "'").lower()


def check(result: Answer, case: dict) -> dict[str, bool]:
    if case["page"] is None:
        return {"says it is not in the documents": declined(result.text)}
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", result.text)}
    return {
        "correct facts": all(re.search(rf"\b(?:{fact})\b", result.text, re.I) for fact in case["facts"]),
        "cites the correct page": any(s.page == case["page"] for s in result.sources if s.number in cited),
        "no made-up citations": not result.invalid_citations,
    }


def main() -> None:
    rag.MODE = "free" if "--free" in sys.argv else "claude"
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    totals: dict[str, list[bool]] = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        collection = get_collection(Path(tmp) / "db")
        ingest_document(build(Path(tmp) / "handbook.pdf"), collection)
        for case in cases:
            try:
                result = answer(collection, case["question"])
            except MissingCredentials as exc:
                raise SystemExit(str(exc))
            checks = check(result, case)
            for name, ok in checks.items():
                totals.setdefault(name, []).append(ok)
            if not all(checks.values()):
                failed = ", ".join(name for name, ok in checks.items() if not ok)
                print(f"FAILED ({failed})\n  Q: {case['question']}\n  A: {result.text}\n")
    print(f"{'Free mode (no model)' if rag.MODE == 'free' else 'Model: ' + MODEL}\n\n| Check | Passed |\n|---|---|")
    for name, results in totals.items():
        print(f"| {name} | {sum(results)}/{len(results)} |")


if __name__ == "__main__":
    main()
