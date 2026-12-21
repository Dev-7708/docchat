# DocChat

Ask questions about your PDFs and get answers that cite the exact page.

DocChat is a retrieval-augmented generation (RAG) app. It finds the passages most relevant to a question
and asks Claude to answer **only from those passages**. When the documents don't contain the answer, the
model is told to say so rather than guess.

![DocChat answering two questions in free mode. The source passage is open on the right, with the quoted sentence highlighted.](docs/screenshot.png)

**Highlights**

- **Measured, not assumed:** adding a reranker raised first-place accuracy from 71% to 83% on questions it was not tuned on, and a harder test on a real 85-page document shows where search still fails ([results](#search-quality)).
- **Checkable answers:** every claim links to its source file and page, and citations to sources that don't exist are flagged.
- **Local search:** embeddings and reranking run on your machine. Only the question and the few matching passages go to the Claude API.
- **Works without an API key:** free mode answers with the exact sentences from your documents. Add a Claude key for written answers.
- **Three ways to use it:** web page, REST API and command line. On the web page, clicking a citation opens the source passage with the quoted words highlighted.

## How it works

```mermaid
flowchart LR
    A[PDF] --> B[Text per page<br>pypdf] --> C[Overlapping chunks<br>LangChain] --> D[(ChromaDB<br>local embeddings)]
    Q[Question] --> E[Find 10 candidates<br>vector search]
    D --> E --> R[Keep best 4<br>cross-encoder reranker] --> F[Numbered sources<br>+ question] --> G[Claude] --> H[Check citations] --> I[Answer with<br>page numbers]
```

## Quick start

Needs Python 3.13. A [Claude API key](https://platform.claude.com/) is optional.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key   # optional: leave this out to use free mode

python -m docchat serve             # open http://127.0.0.1:8000
```

| | Free mode (no key) | With a Claude key |
|---|---|---|
| Answer | The most relevant sentences, word for word | Written by Claude from the passages |
| Can combine facts or rephrase | No | Yes |
| Can make something up | No, it only quotes | Unlikely; citations are checked |
| Cost | Free, runs on your machine | Paid per question |

On first use, two small models are downloaded (about 80 MB each). After that, search runs offline.

Or run it with Docker:

```bash
docker build -t docchat .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=your-key -v docchat-data:/data docchat
```

Or use the command line with the sample PDF:

```bash
python -m docchat ingest sample_docs/leave_policy.pdf
python -m docchat ask "What is the notice period if I resign?"
```

| Endpoint | What it does |
|---|---|
| `POST /documents` | Upload and index a PDF, Word (.docx), .txt or .md file (up to 20 MB) |
| `GET /documents` | List indexed files |
| `DELETE /documents/{name}` | Remove a file from the index |
| `POST /ask` | Ask a question: `{"question": "...", "k": 4}`. Add `"history"` (earlier questions and answers) for a follow-up, or `"file"` to search one document |
| `POST /ask/stream` | Same, but the answer arrives piece by piece as JSON lines |

Interactive API docs are at `/docs`.

| Setting | Default | What it does |
|---|---|---|
| `DOCCHAT_MODEL` | `claude-opus-5-5` | Claude model that writes the answers |
| `DOCCHAT_EFFORT` | `low` | How much effort the model spends |
| `DOCCHAT_MODE` | `auto` | `auto` uses Claude when a key is set and free mode otherwise; `claude` or `free` forces one |
| `DOCCHAT_DAILY_LIMIT` | `0` (off) | Most questions answered per day, for all visitors together |
| `DOCCHAT_DB_DIR` | `.chroma` | Where the index is stored |

## Search quality

If search misses the right passage, the model cannot answer correctly, so search is tested separately.
The questions are about a fictional 12-page handbook whose topics overlap on purpose. Most are worded
differently from the text, such as "If I quit, how long do I have to keep working?" for "notice period".

Settings were chosen on 35 tuning questions, then checked on 24 held-out questions written beforehand.

| Search method | Tuning hit@1 | Tuning hit@3 | Held-out hit@1 | Held-out hit@3 |
|---|---|---|---|---|
| Keyword (BM25) | 31% | 63% | 54% | 75% |
| Hybrid (keyword + vector) | 63% | 77% | 71% | 88% |
| Vector | 83% | 97% | 71% | 96% |
| **Vector + reranker (used)** | **91%** | **100%** | **83%** | **100%** |

*hit@k: the correct page is among the top k chunks.*

**What I learned**

- **Hybrid search did not help here.** It is often recommended, but people rarely use the handbook's own words, so keyword matches pulled wrong pages up. It may still help with documents full of codes or product names.
- **Reranking helped on both sets.** It costs about 0.15 seconds per question on a laptop.
- **These are small tests.** On the held-out set, one question is worth about 4 points, and the gain in hit@1 is 3 questions (17 to 20 of 24). With only 12 chunks, a high hit@3 is also easier to reach than in a large collection.

Reproduce it (no API key needed):

```bash
pip install -r requirements-dev.txt
python -m evals.run_retrieval      # also compares chunk sizes
```

## A harder test: a real document

The handbook above is short and tidy. To see how search holds up on a real document, the same settings
were run on the U.S. Constitution as printed by Congress (85 pages, public domain) with 40 plain-language
questions such as "Do I have to let soldiers stay in my house?".

| Pages searched | Search method | hit@1 | hit@3 | hit@5 |
|---|---|---|---|---|
| All 85 | Vector | 28% | 52% | 60% |
| All 85 | Vector + reranker | 28% | 55% | 70% |
| 38 (index left out) | Vector | 52% | 70% | 78% |
| 38 (index left out) | **Vector + reranker** | **65%** | **82%** | **85%** |

**What this shows**

- **Real documents are much harder.** First-place accuracy drops from 83% on the handbook to 65% here, and to 28% when the index is searched too.
- **The index is the biggest problem.** Pages 39-85 repeat every clause in short form, so they compete with the real text. Some of those "misses" do contain the answer, but citing an index line is a poor citation. Detecting and skipping such pages is the next thing to build.
- **The reranker still helps** on the main text (52% to 65%), but not enough to fix the index problem.
- **Chunk size made little difference** on the main text: hit@1 was 65%, 62% and 65% for 200, 400 and 800 characters.

Nothing was tuned on these questions. Reproduce it with `python -m evals.run_public` (downloads the 4 MB PDF once).

## Answer quality

`python -m evals.run_answers` scores full answers on 16 questions: are the facts right, is the correct page
cited, and are the 4 questions the handbook doesn't cover declined? Claude's answers need an API key to
score. Free mode (`--free`) needs none:

| Free mode check | Passed |
|---|---|
| Correct facts | 11/12 |
| Cites the correct page | 11/12 |
| Says "not found" when the answer is missing | 3/4 |

Free mode decides "not found" from a relevance score. That cut-off was chosen using these same 16
questions, so expect it to do somewhat worse on new ones. Its one wrong "found" was a question about
funeral leave, answered with the annual leave rule.

## Design decisions

- **Chunks never cross pages**, so each citation points to one exact page. The cost is that a sentence split across two pages is also split in the index.
- **Chunk IDs are content hashes.** Uploading the same file twice adds nothing, and uploading a new version removes passages that are no longer in it.
- **Follow-up questions get the earlier turns as context**, so Claude understands "And for managers?". The search also includes the previous question. I have not shown that this helps: in 7 follow-ups I tried on the handbook, searching with the follow-up alone found the right page just as often. The server keeps no chat state; the client sends the earlier turns.
- **Citations are checked in code.** This catches references to sources that don't exist. It does not prove that a cited passage supports the claim.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

30 tests cover free mode, chunking, re-uploads, damaged and scanned PDFs, Word and text files, citations, streaming,
follow-up questions, API errors, the daily limit, reranking and search quality.
They use a fake Claude client, so they need no API key. GitHub Actions runs them on every push.

## Limitations

- Word and text files have no page numbers, so their citations name the file only.

- Scanned PDFs need the optional OCR install: `pip install -r requirements-ocr.txt`. It takes about 2 seconds per page, reads at most 50 scanned pages per file, and can misread small or handwritten text. Its test runs only where OCR is installed, not on GitHub.
- Answer scoring uses simple rules, so it can miss a wrong statement that sits next to a correct fact.
- There are no user accounts, and everyone shares one index. For a public demo, set `DOCCHAT_DAILY_LIMIT` and also a spend limit on the API key itself: the daily count is kept in memory, so it resets when the server restarts.
