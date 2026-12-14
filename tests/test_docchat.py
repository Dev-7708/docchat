from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from docchat import api, rag
from docchat.ingest import Chunk, add_chunks, get_collection, ingest_pdf, split_pages

SAMPLE = Path(__file__).parent.parent / "sample_docs" / "leave_policy.pdf"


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
