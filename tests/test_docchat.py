import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from docchat import api, rag
from docchat.ingest import (Chunk, UnreadablePDF, add_chunks, get_collection, ingest_pdf, list_documents,
                            read_pdf, split_pages)
from evals.make_handbook import build
from evals.run_retrieval import evaluate, first_correct_rank, summarise

ROOT = Path(__file__).parent.parent
SAMPLE = ROOT / "sample_docs" / "leave_policy.pdf"


class FakeClaude:
    """Stands in for anthropic.Anthropic so tests need no network or API key."""

    def __init__(self, reply="Employees get 24 days of paid leave [1].", stop_reason="end_turn"):
        self.calls = []
        self.reply, self.stop_reason = reply, stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text=self.reply)])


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
    assert "No documents" in rag.answer(collection, "anything", client=claude).text
    assert claude.calls == []


def test_refusal_is_reported(collection):
    add_chunks(collection, [Chunk("text", "a.pdf", 1)])
    result = rag.answer(collection, "q", client=FakeClaude(reply="", stop_reason="refusal"))
    assert "declined" in result.text


def test_ingest_real_pdf(collection):
    assert ingest_pdf(SAMPLE, collection) > 0
    assert rag.retrieve(collection, "notice period for resignation", k=1)[0].source == "leave_policy.pdf"


def test_api_upload_and_ask(monkeypatch, collection):
    monkeypatch.setattr(api, "collection", collection)
    monkeypatch.setattr(api, "answer", lambda col, q, k=4: rag.answer(col, q, client=FakeClaude(), k=k))
    web = TestClient(api.app)
    with SAMPLE.open("rb") as f:
        up = web.post("/documents", files={"file": ("leave_policy.pdf", f, "application/pdf")})
    assert up.status_code == 200 and up.json()["chunks_added"] > 0
    res = web.post("/ask", json={"question": "How many leave days?"})
    assert res.status_code == 200 and res.json()["sources"]
    assert web.post("/documents", files={"file": ("notes.txt", b"x", "text/plain")}).status_code == 400


def make_pdf(path, text):
    pdf = canvas.Canvas(str(path))
    if text:
        pdf.drawString(60, 700, text)
    pdf.showPage()
    pdf.save()
    return path


def test_updated_pdf_replaces_its_old_chunks(collection, tmp_path):
    add_chunks(collection, [Chunk("Lunch is at noon.", "other.pdf", 1)])
    ingest_pdf(make_pdf(tmp_path / "policy.pdf", "Leave is 24 days."), collection)
    ingest_pdf(make_pdf(tmp_path / "policy.pdf", "Leave is 30 days."), collection)
    texts = collection.get()["documents"]
    assert sorted(texts) == ["Leave is 30 days.", "Lunch is at noon."]
    assert list_documents(collection) == {"other.pdf": 1, "policy.pdf": 1}


def test_damaged_and_scanned_pdfs_are_rejected(collection, tmp_path):
    damaged = tmp_path / "damaged.pdf"
    damaged.write_bytes(b"not a pdf")
    with pytest.raises(UnreadablePDF, match="could not be read"):
        ingest_pdf(damaged, collection)
    with pytest.raises(UnreadablePDF, match="no text"):
        ingest_pdf(make_pdf(tmp_path / "scan.pdf", ""), collection)
    assert collection.count() == 0


def test_citations_to_missing_sources_are_flagged(collection):
    add_chunks(collection, [Chunk("Employees receive 24 days of leave.", "policy.pdf", 2)])
    result = rag.answer(collection, "q", client=FakeClaude(reply="24 days [1], or 30 [7]."))
    assert result.invalid_citations == [7]


def test_missing_credentials_give_a_clear_error(collection):
    def create(**kwargs):
        raise TypeError("Could not resolve authentication method.")
    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    add_chunks(collection, [Chunk("text", "a.pdf", 1)])
    with pytest.raises(rag.MissingCredentials):
        rag.answer(collection, "q", client=client)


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
    """Guards the default settings: the right page is in the top 3 for at least 90% of questions."""
    questions = json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    pages = read_pdf(build(tmp_path / "handbook.pdf"))
    _, ranks = evaluate(pages, questions, size=800, overlap=120)
    assert summarise(ranks)["hit@3"] >= 0.9
