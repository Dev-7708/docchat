"""Command line: python -m docchat ingest FILE.pdf ... | python -m docchat ask "question" | python -m docchat serve"""
import argparse
from pathlib import Path

from .ingest import UnreadableDocument, get_collection, ingest_document
from .rag import MissingCredentials, answer


def main() -> None:
    parser = argparse.ArgumentParser(prog="docchat", description="Chat with your documents (RAG + Claude)")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest_cmd = sub.add_parser("ingest", help="add PDF, Word or text files to the vector database")
    ingest_cmd.add_argument("files", nargs="+", type=Path)
    ask_cmd = sub.add_parser("ask", help="ask a question about the ingested documents")
    ask_cmd.add_argument("question")
    ask_cmd.add_argument("-k", type=int, default=4, help="how many chunks to retrieve")
    serve_cmd = sub.add_parser("serve", help="start the web app")
    serve_cmd.add_argument("--port", type=int, default=8000)
    serve_cmd.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 inside a container")
    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn
        uvicorn.run("docchat.api:app", host=args.host, port=args.port)
        return

    collection = get_collection()
    if args.command == "ingest":
        for path in args.files:
            try:
                print(f"{path.name}: {ingest_document(path, collection)} chunks")
            except (UnreadableDocument, FileNotFoundError) as exc:
                raise SystemExit(f"Error: {exc}")
    else:
        try:
            result = answer(collection, args.question, k=args.k)
        except MissingCredentials as exc:
            raise SystemExit(str(exc))
        if result.mode == "free":
            print("Free mode (no API key): the most relevant sentences, word for word.\n")
        print(result.text, "\n")
        for s in result.sources:
            print(f"  [{s.number}] {s.label}  (distance {s.distance:.3f})")
        if result.invalid_citations:
            print(f"  Warning: the answer cites sources that do not exist: {result.invalid_citations}")


if __name__ == "__main__":
    main()
