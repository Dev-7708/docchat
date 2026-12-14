"""Command line: python -m docchat ingest FILE.pdf ... | python -m docchat ask "question" | python -m docchat serve"""
import argparse
from pathlib import Path

from .ingest import get_collection, ingest_pdf
from .rag import answer


def main() -> None:
    parser = argparse.ArgumentParser(prog="docchat", description="Chat with your PDFs (RAG + Claude)")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest_cmd = sub.add_parser("ingest", help="add PDFs to the vector database")
    ingest_cmd.add_argument("files", nargs="+", type=Path)
    ask_cmd = sub.add_parser("ask", help="ask a question about the ingested PDFs")
    ask_cmd.add_argument("question")
    ask_cmd.add_argument("-k", type=int, default=4, help="how many chunks to retrieve")
    serve_cmd = sub.add_parser("serve", help="start the web app")
    serve_cmd.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn
        uvicorn.run("docchat.api:app", host="127.0.0.1", port=args.port)
        return

    collection = get_collection()
    if args.command == "ingest":
        for path in args.files:
            print(f"{path.name}: {ingest_pdf(path, collection)} chunks")
    else:
        try:
            result = answer(collection, args.question, k=args.k)
        except TypeError as exc:
            if "authentication" not in str(exc):
                raise
            raise SystemExit("No Claude API credentials found. Run `ant auth login`, "
                             "or set ANTHROPIC_API_KEY, then try again.")
        print(result.text, "\n")
        for s in result.sources:
            print(f"  [{s.number}] {s.source}, page {s.page}  (distance {s.distance:.3f})")


if __name__ == "__main__":
    main()
