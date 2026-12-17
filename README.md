# DocChat

Ask questions about your PDFs and get answers that cite the exact page.

DocChat is a retrieval-augmented generation (RAG) app. It finds the passages most relevant to a question
and asks Claude to answer **only from those passages**. When the documents don't contain the answer, the
model is told to say so rather than guess.

**Highlights**

- **Measured, not assumed:** the correct page is in the top 3 results for 97% of 35 test questions ([results](#retrieval-quality)).
- **Checkable answers:** every claim links to its source file and page, and citations to sources that don't exist are flagged.
- **Local search:** embeddings run on your machine. Only the question and the few matching passages go to the Claude API.
- **Three ways to use it:** web page, REST API and command line.

## How it works

```mermaid
flowchart LR
    A[PDF] --> B[Text per page<br>pypdf] --> C[Overlapping chunks<br>LangChain] --> D[(ChromaDB<br>local embeddings)]
    Q[Question] --> E[Find top 4 chunks<br>cosine similarity]
    D --> E --> F[Numbered sources<br>+ question] --> G[Claude] --> H[Check citations] --> I[Answer with<br>page numbers]
```

## Quick start

Needs Python 3.13 and a [Claude API key](https://platform.claude.com/).

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key

python -m docchat serve        # open http://127.0.0.1:8000
```

The first upload downloads a small embedding model (about 80 MB); after that, search runs offline.

Or use the command line with the sample PDF:

```bash
python -m docchat ingest sample_docs/leave_policy.pdf
python -m docchat ask "What is the notice period if I resign?"
```

| Endpoint | What it does |
|---|---|
| `POST /documents` | Upload and index a PDF (up to 20 MB) |
| `GET /documents` | List indexed files |
| `POST /ask` | Ask a question: `{"question": "...", "k": 4}` |

Interactive API docs are at `/docs`. To change the model, set `DOCCHAT_MODEL` (default `claude-opus-5-5`)
or `DOCCHAT_EFFORT` (default `low`).

## Retrieval quality

If retrieval misses the right passage, the model cannot answer correctly, so it is tested separately.
The test set has 35 questions about a fictional 12-page handbook. Most are worded differently from the
text ("If I quit, how long do I have to keep working?" for "notice period"), and topics overlap on purpose.

| Chunk size | Overlap | Chunks | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|---|
| 200 | 30 | 47 | 83% | 94% | 94% | 0.88 |
| 400 | 60 | 24 | 86% | 91% | 100% | 0.91 |
| **800 (default)** | 120 | 12 | 83% | 97% | 97% | 0.89 |

*hit@k: the correct page is among the top k chunks. MRR: average of 1/rank of the first correct chunk.*

**What this shows:** the three sizes perform similarly on a set this small, where one question is worth
about 3 points. The misses are more useful. "What do I earn for recommending a friend for a job?" fails
because the answer is one sentence on a page about probation. Combining keyword and semantic search, or
adding a reranker, would be the next thing to try.

Reproduce it (no API key needed):

```bash
pip install -r requirements-dev.txt
python -m evals.run_retrieval
```

## Design decisions

- **Chunks never cross pages**, so each citation points to one exact page. The cost is that a sentence split across two pages is also split in the index.
- **Chunk IDs are content hashes.** Uploading the same file twice adds nothing, and uploading a new version removes passages that are no longer in it.
- **Citations are checked in code.** This catches references to sources that don't exist. It does not prove that a cited passage supports the claim.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

15 tests cover chunking, re-uploads, damaged and scanned PDFs, citations, API errors and retrieval quality.
They use a fake Claude client, so they need no API key. GitHub Actions runs them on every push.

## Limitations

- Scanned PDFs are rejected because there is no OCR.
- Answer quality is not scored automatically yet; only retrieval is.
- There are no user accounts. The app is meant to run locally, not on the public internet.
