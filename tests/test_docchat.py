import json
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfgen import canvas

from docchat import api, rag
from docchat.ingest import (Chunk, UnreadableDocument, add_chunks, get_collection, ingest_document, list_documents,
                            read_pdf, split_pages)
from docchat.rerank import best_first
from evals.make_handbook import build
from evals import run_public
from evals.keyword import bm25_ranking, fuse
from evals.run_answers import check
from evals.run_retrieval import evaluate, first_correct_rank, load_questions, summarise

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "sample_docs" / "leave_policy.pdf"


class FakeClaude:
    """Stands in for anthropic.Anthropic so tests need no network or API key."""

    def __init__(self, reply="Employees get 24 days of paid leave [1].", stop_reason="end_turn"):
        self.calls = []
        self.reply, self.stop_reason = reply, stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create, stream=self._stream))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text=self.reply)])

    @contextmanager
    def _stream(self, **kwargs):
        """Like the SDK's streaming helper: the reply arrives word by word."""
        final = self._create(**kwargs)
        pieces = self.reply.replace(" ", " \n").split("\n")
        yield SimpleNamespace(text_stream=iter(pieces), get_final_message=lambda: final)


@pytest.fixture
def collection():
    col = get_collection(None)
    for item in col.get()["ids"]:
        col.delete(ids=[item])
    return col


def test_split_keeps_page_numbers_and_overlaps():
    pages = [(1, "alpha " * 300), (2, "beta " * 50)]
    chunks = split_pages(pages, "doc.pdf", chunk_size=200, chunk_overlap=40)
    assert {c.page for c in chunks} == {1, 2}
    assert all(len(c.text) <= 200 for c in chunks)
    assert all(c.source == "doc.pdf" for c in chunks)


def test_adding_the_same_chunk_twice_does_not_duplicate(collection):
    chunk = Chunk("Paid leave is 24 days a year.", "policy.pdf", 1)
    add_chunks(collection, [chunk])
    add_chunks(collection, [chunk])
    assert collection.count() == 1


def test_retrieve_finds_the_relevant_chunk(collection):
    add_chunks(collection, [
        Chunk("Employees receive 24 days of paid annual leave.", "policy.pdf", 2),
        Chunk("The office cafeteria serves lunch from noon.", "policy.pdf", 5),
    ])
    sources = rag.retrieve(collection, "How many days of annual leave do I get?", k=1)
    assert sources[0].page == 2


def test_answer_sends_numbered_sources_and_returns_citations(collection):
    add_chunks(collection, [Chunk("Employees receive 24 days of paid annual leave.", "policy.pdf", 2)])
    claude = FakeClaude()
    result = rag.answer(collection, "How much leave?", client=claude, k=1)
    prompt = claude.calls[0]["messages"][0]["content"]
    assert "[1] (policy.pdf, page 2)" in prompt and "Question: How much leave?" in prompt
    assert claude.calls[0]["system"] == rag.SYSTEM_PROMPT
    assert result.text.endswith("[1].") and result.sources[0].page == 2


def test_answer_without_documents_does_not_call_claude(collection):
    claude = FakeClaude()
    assert "nothing to search" in rag.answer(collection, "anything", client=claude).text
    assert claude.calls == []


def test_refusal_is_reported(collection):
    add_chunks(collection, [Chunk("text", "a.pdf", 1)])
    result = rag.answer(collection, "q", client=FakeClaude(reply="", stop_reason="refusal"))
    assert "declined" in result.text


def test_ingest_real_pdf(collection):
    assert ingest_document(SAMPLE, collection) > 0
    assert rag.retrieve(collection, "notice period for resignation", k=1)[0].source == "leave_policy.pdf"


def test_api_upload_and_ask(monkeypatch, collection):
    monkeypatch.setattr(api, "collection", collection)
    monkeypatch.setattr(api, "answer", lambda *args, **kwargs: rag.answer(*args, client=FakeClaude(), **kwargs))
    web = TestClient(api.app)
    with SAMPLE.open("rb") as f:
        up = web.post("/documents", files={"file": ("leave_policy.pdf", f, "application/pdf")})
    assert up.status_code == 200 and up.json()["chunks_added"] > 0
    res = web.post("/ask", json={"question": "How many leave days?"})
    assert res.status_code == 200 and res.json()["sources"]
    assert web.post("/documents", files={"file": ("photo.png", b"x", "image/png")}).status_code == 400


def make_pdf(path, text):
    pdf = canvas.Canvas(str(path))
    if text:
        pdf.drawString(60, 700, text)
    pdf.showPage()
    pdf.save()
    return path


def test_updated_pdf_replaces_its_old_chunks(collection, tmp_path):
    add_chunks(collection, [Chunk("Lunch is at noon.", "other.pdf", 1)])
    ingest_document(make_pdf(tmp_path / "policy.pdf", "Leave is 24 days."), collection)
    ingest_document(make_pdf(tmp_path / "policy.pdf", "Leave is 30 days."), collection)
    texts = collection.get()["documents"]
    assert sorted(texts) == ["Leave is 30 days.", "Lunch is at noon."]
    assert list_documents(collection) == {"other.pdf": 1, "policy.pdf": 1}


def test_damaged_and_scanned_pdfs_are_rejected(collection, tmp_path):
    damaged = tmp_path / "damaged.pdf"
    damaged.write_bytes(b"not a pdf")
    with pytest.raises(UnreadableDocument, match="could not be read"):
        ingest_document(damaged, collection)
    with pytest.raises(UnreadableDocument, match="no text"):
        ingest_document(make_pdf(tmp_path / "scan.pdf", ""), collection)
    assert collection.count() == 0


def test_citations_to_missing_sources_are_flagged(collection):
    add_chunks(collection, [Chunk("Employees receive 24 days of leave.", "policy.pdf", 2)])
    result = rag.answer(collection, "q", client=FakeClaude(reply="24 days [1], or 30 [7]."))
    assert result.invalid_citations == [7]


def test_missing_credentials_give_a_clear_error(monkeypatch, collection):
    def create(**kwargs):
        raise TypeError("Could not resolve authentication method.")
    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    add_chunks(collection, [Chunk("The notice period is 30 days.", "a.pdf", 1)])
    monkeypatch.setattr(rag, "MODE", "claude")
    with pytest.raises(rag.MissingCredentials):
        rag.answer(collection, "q", client=client)
    monkeypatch.setattr(rag, "MODE", "auto")  # without a key, auto mode answers with quotes instead
    assert rag.answer(collection, "How long is the notice period?", client=client).mode == "free"


def test_api_rejects_bad_input(monkeypatch, collection):
    monkeypatch.setattr(api, "collection", collection)
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 100)
    web = TestClient(api.app)

    def upload(data):
        return web.post("/documents", files={"file": ("a.pdf", data, "application/pdf")}).status_code

    assert upload(b"not a pdf") == 422
    assert upload(b"x" * 101) == 413
    assert web.post("/ask", json={"question": "  "}).status_code == 400
    assert web.post("/ask", json={"question": "leave?", "k": 0}).status_code == 422
    assert web.get("/documents").json() == []


def test_retrieval_metrics():
    assert first_correct_rank([4, 2, 2], 2) == 2 and first_correct_rank([4], 2) is None
    scores = summarise([1, 2, None, 1])
    assert scores["hit@1"] == 0.5 and scores["hit@3"] == 0.75 and scores["mrr"] == 0.625


def test_retrieval_quality_does_not_regress(tmp_path):
    """Guards the default settings on both question sets."""
    pages = read_pdf(build(tmp_path / "handbook.pdf"))
    for name in ("questions.json", "questions_heldout.json"):
        scores = summarise(evaluate(pages, load_questions(name)))
        assert scores["hit@1"] >= 0.75 and scores["hit@3"] >= 0.9


def test_reranker_moves_the_best_passage_to_the_top():
    passages = ["The office cafeteria serves lunch from noon.", "Resigning staff must give 30 days of notice."]
    assert best_first("How long is the notice period?", passages) == [1, 0]


def test_keyword_search_and_rank_fusion():
    assert bm25_ranking("vpn laptop", ["sick leave", "use the vpn on a laptop", "a laptop"]) == [1, 2]
    assert fuse([0, 1, 2], [1, 2]) == [1, 2, 0]


def test_answer_checks():
    sources = [rag.Source(1, "h.pdf", 5, "text", 0.1)]
    case = {"page": 5, "facts": ["60", "30"]}
    assert all(check(rag.Answer("60 days, or 30 [1].", sources), case).values())
    wrong = check(rag.Answer("300 days [9].", sources, [9]), case)
    assert not any(wrong.values())
    unanswerable = {"page": None, "facts": []}
    assert all(check(rag.Answer("I couldn\u2019t find that in the documents.", sources), unanswerable).values())
    assert not any(check(rag.Answer("Smart casual [1].", sources), unanswerable).values())


def test_streaming_gives_sources_then_text_then_the_checked_answer(collection):
    add_chunks(collection, [Chunk("Employees receive 24 days of paid annual leave.", "policy.pdf", 2)])
    events = list(rag.stream_answer(collection, "How much leave?", client=FakeClaude(reply="24 days [1] or [5]."), k=1))
    kinds = [kind for kind, _ in events]
    assert kinds[0] == "sources" and kinds[-1] == "answer" and set(kinds[1:-1]) == {"text"}
    assert "".join(value for kind, value in events if kind == "text") == "24 days [1] or [5]."
    assert events[-1][1].invalid_citations == [5]
    collection.delete(ids=collection.get()["ids"])
    assert [kind for kind, _ in rag.stream_answer(collection, "q", client=FakeClaude())] == ["answer"]


def test_api_streams_json_lines_and_reports_errors(monkeypatch, collection):
    monkeypatch.setattr(api, "collection", collection)
    add_chunks(collection, [Chunk("Employees receive 24 days of paid annual leave.", "policy.pdf", 2)])
    web = TestClient(api.app)

    claude = FakeClaude()
    monkeypatch.setattr(api, "stream_answer", lambda *a, **kw: rag.stream_answer(*a, client=claude, **kw))
    lines = [json.loads(line) for line in web.post("/ask/stream", json={"question": "leave?"}).text.splitlines()]
    assert lines[0]["type"] == "sources" and lines[0]["sources"][0]["page"] == 2
    assert lines[-1] == {"type": "done", "answer": "Employees get 24 days of paid leave [1].", "mode": "claude",
                         "invalid_citations": []}

    history = [{"question": "How much leave?", "answer": "24 days [1]."}]
    web.post("/ask/stream", json={"question": "Can I carry it forward?", "history": history})
    assert [m["role"] for m in claude.calls[-1]["messages"]] == ["user", "assistant", "user"]

    def no_key(col, q, **kwargs):
        raise rag.MissingCredentials("no key")
        yield
    monkeypatch.setattr(api, "stream_answer", no_key)
    assert json.loads(web.post("/ask/stream", json={"question": "leave?"}).text)["type"] == "error"
    assert web.post("/ask/stream", json={"question": " "}).status_code == 400


def test_api_removes_one_document(monkeypatch, collection):
    monkeypatch.setattr(api, "collection", collection)
    add_chunks(collection, [Chunk("Leave is 24 days.", "policy v2.pdf", 1), Chunk("More leave rules.", "policy v2.pdf", 2),
                            Chunk("Lunch is at noon.", "other.pdf", 1)])
    web = TestClient(api.app)
    assert web.delete("/documents/policy%20v2.pdf").json() == {"file": "policy v2.pdf", "chunks_removed": 2, "total_chunks": 1}
    assert web.get("/documents").json() == [{"file": "other.pdf", "chunks": 1}]
    assert web.delete("/documents/policy%20v2.pdf").status_code == 404


def test_follow_up_uses_the_previous_question_for_search_and_context(collection):
    add_chunks(collection, [
        Chunk("The notice period is 30 days for staff and 60 days for managers.", "policy.pdf", 5),
        Chunk("Managers approve annual leave requests.", "policy.pdf", 1),
    ])
    claude = FakeClaude()
    history = [rag.Turn("What is the notice period if I resign?", "It is 30 days [2].")]
    result = rag.answer(collection, "And for managers?", client=claude, k=1, history=history)
    assert result.sources[0].page == 5
    assert rag.search_query("And for managers?", history) == "What is the notice period if I resign? And for managers?"
    assert rag.search_query("And for managers?", None) == "And for managers?"
    messages = claude.calls[0]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == "It is 30 days."  # old citation numbers are removed
    assert "Question: And for managers?" in messages[2]["content"]


def test_word_and_text_files_are_indexed_without_page_numbers(collection, tmp_path):
    word = Document()
    word.add_paragraph("Parking is free for all employees.")
    word.add_table(rows=1, cols=2).rows[0].cells[1].text = "Visitors pay INR 50 per hour."
    word.save(str(tmp_path / "parking.docx"))
    (tmp_path / "notes.md").write_text("The gym opens at 6 am.", encoding="utf-8")
    assert ingest_document(tmp_path / "parking.docx", collection) == 1
    assert ingest_document(tmp_path / "notes.md", collection) == 1

    source = rag.retrieve(collection, "How much do visitors pay for parking?", k=1)[0]
    assert source.label == "parking.docx" and "INR 50" in source.text
    assert "[1] (parking.docx)\n" in rag.build_prompt("q", [source])

    (tmp_path / "broken.docx").write_bytes(b"not a word file")
    (tmp_path / "empty.txt").write_text("  ")
    for name in ("broken.docx", "empty.txt", "photo.png"):
        with pytest.raises(UnreadableDocument):
            ingest_document(tmp_path / name, collection)


def test_search_can_be_limited_to_one_document(monkeypatch, collection):
    add_chunks(collection, [Chunk("Annual leave is 24 days.", "india.pdf", 1), Chunk("Annual leave is 28 days.", "uk.pdf", 1)])
    assert [s.source for s in rag.retrieve(collection, "How much annual leave?", source="uk.pdf")] == ["uk.pdf"]
    assert len(rag.retrieve(collection, "How much annual leave?")) == 2
    assert rag.retrieve(collection, "How much annual leave?", source="missing.pdf") == []

    monkeypatch.setattr(api, "collection", collection)
    monkeypatch.setattr(api, "answer", lambda *args, **kwargs: rag.answer(*args, client=FakeClaude(), **kwargs))
    sources = TestClient(api.app).post("/ask", json={"question": "leave?", "file": "india.pdf"}).json()["sources"]
    assert [s["file"] for s in sources] == ["india.pdf"]


def test_scanned_pdf_is_read_with_ocr(collection, tmp_path):
    pytest.importorskip("rapidocr_onnxruntime")  # optional: pip install -r requirements-ocr.txt
    pytest.importorskip("pypdfium2")
    image = Image.new("RGB", (1240, 600), "white")
    ImageDraw.Draw(image).text((100, 150), "Meals are reimbursed up to INR 1,500 per day.", fill="black",
                               font=ImageFont.load_default(40))
    image.save(tmp_path / "page.png")
    pdf = canvas.Canvas(str(tmp_path / "scan.pdf"), pagesize=(595, 288))
    pdf.drawImage(str(tmp_path / "page.png"), 0, 0, 595, 288)
    pdf.showPage()
    pdf.save()
    assert ingest_document(tmp_path / "scan.pdf", collection) == 1
    source = rag.retrieve(collection, "What is the meal allowance?", k=1)[0]
    assert "1,500" in source.text and source.label == "scan.pdf, page 1"


def test_daily_question_limit(monkeypatch, collection):
    monkeypatch.setattr(api, "collection", collection)
    monkeypatch.setattr(api, "answer", lambda *args, **kwargs: rag.answer(*args, client=FakeClaude(), **kwargs))
    monkeypatch.setattr(api, "DAILY_LIMIT", 2)
    monkeypatch.setattr(api, "_usage", {"day": None, "count": 0})
    web = TestClient(api.app)

    def ask():
        return web.post("/ask", json={"question": "leave?"}).status_code

    assert [ask(), ask(), ask()] == [200, 200, 429]
    assert web.post("/ask", json={"question": " "}).status_code == 400  # empty questions are not counted
    assert web.post("/ask/stream", json={"question": "leave?"}).status_code == 429
    monkeypatch.setitem(api._usage, "day", date(2000, 1, 1))  # a new day starts a new count
    assert ask() == 200


def test_public_document_labels_and_ranking():
    pages = [(1, "No Soldier shall, in time of peace be quar-\ntered in any house"), (2, "Index: soldiers")]
    run_public.check_labels(pages, [{"pages": [1], "evidence": ["be quartered in any house"]}])
    with pytest.raises(AssertionError, match="quote not found"):
        run_public.check_labels(pages, [{"pages": [2], "evidence": ["be quartered in any house"]}])
    assert run_public.first_correct_rank([9, 8, 25], [8, 25]) == 2
    assert run_public.first_correct_rank([9], [8, 25]) is None
    questions = json.loads((ROOT / "evals" / "public_questions.json").read_text(encoding="utf-8"))
    assert len(questions) == 40 and all(q["pages"] and q["evidence"] for q in questions)


def test_free_mode_quotes_the_best_sentence_and_admits_weak_matches(monkeypatch, collection):
    monkeypatch.setattr(rag, "MODE", "free")
    add_chunks(collection, [
        Chunk("Sick leave is separate.\nThe notice period is 30 days for staff\nand 60 days for managers. Laptops "
              "must be returned on the last day.", "policy.pdf", 5),
        Chunk("The cafeteria serves lunch from noon. Coffee is free.", "policy.pdf", 9),
    ])
    result = rag.answer(collection, "How long is the notice period?")
    assert result.mode == "free" and result.invalid_citations == []
    assert result.text.startswith("\u201cThe notice period is 30 days for staff and 60 days for managers.\u201d [1]")
    assert "cafeteria" not in result.text

    weak = rag.answer(collection, "What is the capital of France?")
    assert weak.text.startswith(rag.NOT_FOUND) and "closest text" in weak.text

    events = list(rag.stream_answer(collection, "How long is the notice period?"))
    assert [kind for kind, _ in events] == ["sources", "answer"] and events[-1][1].mode == "free"

    monkeypatch.setattr(api, "collection", collection)
    web = TestClient(api.app)
    assert web.get("/status").json() == {"mode": "free", "documents": 1, "sample": True}
    assert web.post("/ask", json={"question": "How long is the notice period?"}).json()["mode"] == "free"


def test_split_sentences_joins_wrapped_lines_and_drops_headings():
    text = "Notice Period\nThe notice period is 30 days for staff\nand 60 days for managers. Laptops must be returned."
    assert rag.split_sentences(text) == ["The notice period is 30 days for staff and 60 days for managers.",
                                         "Laptops must be returned."]


def test_web_page_assets_and_one_click_sample(monkeypatch, collection):
    monkeypatch.setattr(api, "collection", collection)
    web = TestClient(api.app)
    page = web.get("/").text
    for asset in ("/static/app.css", "/static/app.js"):
        assert asset in page and web.get(asset).status_code == 200
    assert web.post("/documents/sample").json()["file"] == "leave_policy.pdf"
    assert web.get("/documents").json() == [{"file": "leave_policy.pdf", "chunks": 3}]
    monkeypatch.setattr(api, "SAMPLE", Path("missing.pdf"))
    assert web.post("/documents/sample").status_code == 404
