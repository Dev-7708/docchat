"""Retrieval-augmented generation: find the most relevant chunks, then ask Claude to answer from them."""
from __future__ import annotations

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

import anthropic

from .rerank import best_first, scores

MODEL = os.environ.get("DOCCHAT_MODEL", "claude-opus-5-5")
CANDIDATES = 10  # how many vector search results the reranker looks at
MAX_HISTORY = 5  # how many earlier turns are sent with a follow-up question
# auto: Claude writes the answer if an API key is set, otherwise free mode. claude / free force one of them.
MODE = os.environ.get("DOCCHAT_MODE", "auto")
WEAK_MATCH = -5.0  # reranker score below which free mode says it found no clear answer
NOT_FOUND = "I couldn't find that in the documents."
EFFORT = os.environ.get("DOCCHAT_EFFORT", "low")  # Q&A over short context does well at low effort

SYSTEM_PROMPT = """You answer questions using only the numbered sources provided.
- Cite every claim with its source number in square brackets, like [1] or [2][3].
- If the sources do not contain the answer, say "I couldn't find that in the documents." Do not guess.
- Be concise: a few sentences or a short list.
- Earlier turns are context for follow-up questions. Source numbers always refer to the latest sources."""


class MissingCredentials(RuntimeError):
    """No Claude API credentials were found."""


@dataclass
class Source:
    number: int
    source: str
    page: int
    text: str
    distance: float

    @property
    def label(self) -> str:
        """Where the text came from, such as "policy.pdf, page 3". Word and text files have no pages."""
        return f"{self.source}, page {self.page}" if self.page else self.source


@dataclass
class Turn:
    """One earlier question and its answer, sent back by the client with a follow-up question."""
    question: str
    answer: str


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)  # cited numbers that match no source
    mode: str = "claude"  # "free" when the answer is quoted sentences instead of text written by Claude


def retrieve(collection, question: str, k: int = 4, rerank: bool = True, source: str | None = None) -> list[Source]:
    """Return the k most relevant chunks: vector search finds candidates, then a reranker orders them.

    With source set, only that file is searched.
    """
    where = {"source": source} if source else None
    total = len(collection.get(where=where, include=[])["ids"]) if where else collection.count()
    if total == 0:
        return []
    wanted = max(k, CANDIDATES) if rerank else k
    result = collection.query(query_texts=[question], n_results=min(wanted, total), where=where)
    found = list(zip(result["documents"][0], result["metadatas"][0], result["distances"][0]))
    if rerank:
        found = [found[i] for i in best_first(question, [text for text, _, _ in found])]
    return [Source(number=n, source=meta["source"], page=meta["page"], text=text, distance=distance)
            for n, (text, meta, distance) in enumerate(found[:k], start=1)]


def build_prompt(question: str, sources: list[Source]) -> str:
    blocks = "\n\n".join(f"[{s.number}] ({s.label})\n{s.text}" for s in sources)
    return f"Sources:\n\n{blocks}\n\nQuestion: {question}"


def find_invalid_citations(text: str, sources: list[Source]) -> list[int]:
    """Return citation numbers in the answer that do not match any source we sent."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    return sorted(cited - {s.number for s in sources})


NO_DOCUMENTS = "There is nothing to search yet. Add a document first."


def search_query(question: str, history: list[Turn] | None) -> str:
    """A follow-up such as "And for managers?" means little alone, so search with the previous question too."""
    return f"{history[-1].question} {question}" if history else question


def _messages(question: str, sources: list[Source], history: list[Turn] | None) -> list[dict]:
    messages = []
    for turn in (history or [])[-MAX_HISTORY:]:
        earlier = re.sub(r"\s*\[\d+\]", "", turn.answer).strip()  # old source numbers would be misleading
        if turn.question.strip() and earlier:
            messages += [{"role": "user", "content": turn.question}, {"role": "assistant", "content": earlier}]
    return messages + [{"role": "user", "content": build_prompt(question, sources)}]


def _request(question: str, sources: list[Source], history: list[Turn] | None) -> dict:
    return dict(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM_PROMPT,
        output_config={"effort": EFFORT},
        # If a safety classifier declines, the API retries on a suitable fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=_messages(question, sources, history),
    )


def _explain(exc: TypeError) -> Exception:
    """The SDK raises TypeError when it finds no API key or login; give that a clear message."""
    if "authentication" not in str(exc):
        return exc
    return MissingCredentials("No Claude API credentials found. Set ANTHROPIC_API_KEY and try again.")


def current_mode() -> str:
    """Which mode a question will most likely use (auto mode decides by whether an API key is set)."""
    if MODE != "auto":
        return MODE
    return "claude" if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") else "free"


def split_sentences(text: str) -> list[str]:
    """Split a passage into sentences, joining lines that a PDF wrapped and leaving out headings.

    A heading is guessed as a short line without end punctuation that is followed by a capital letter.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    body = []
    for i, line in enumerate(lines):
        following = lines[i + 1] if i + 1 < len(lines) else ""
        after_sentence = i == 0 or lines[i - 1][-1] in ".!?:"
        is_heading = len(line) < 50 and line[-1] not in ".!?:,;" and after_sentence and following[:1].isupper()
        if not is_heading:
            body.append(line)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(body)) if len(s.strip()) > 15]


def quote_answer(question: str, sources: list[Source]) -> Answer:
    """Free mode: answer with the most relevant sentences from the sources, word for word. No API key needed.

    Nothing is written by a language model, so nothing can be made up, but the answer is not rephrased
    and cannot combine facts. A weak best match is reported as not found, with the closest text shown.
    """
    sentences = [(source, sentence) for source in sources for sentence in split_sentences(source.text)]
    if not sentences:
        return Answer(NOT_FOUND, sources, mode="free")
    relevance = scores(question, [sentence for _, sentence in sentences])
    ranked = sorted(zip(relevance, sentences), key=lambda pair: -pair[0])
    best = ranked[0][0]
    if best < WEAK_MATCH:
        source, sentence = ranked[0][1]
        return Answer(f"{NOT_FOUND} The closest text is:\n\u201c{sentence}\u201d [{source.number}]", sources, mode="free")
    chosen = [pair for score, pair in ranked[:3] if score >= max(best - 3, WEAK_MATCH)]
    text = "\n".join(f"\u201c{sentence}\u201d [{source.number}]" for source, sentence in chosen)
    return Answer(text, sources, mode="free")


def _use_free_mode(client, exc: Exception | None = None) -> bool:
    """Free mode is used when asked for, or in auto mode when no API key was found."""
    if exc is None:
        return MODE == "free" and client is None
    return MODE == "auto" and isinstance(exc, MissingCredentials)


def _finish(message, sources: list[Source]) -> Answer:
    if message.stop_reason == "refusal":
        return Answer("The model declined to answer this question.", sources)
    text = "".join(block.text for block in message.content if block.type == "text").strip()
    return Answer(text, sources, find_invalid_citations(text, sources))


def answer(collection, question: str, client: anthropic.Anthropic | None = None, k: int = 4,
           history: list[Turn] | None = None, source: str | None = None) -> Answer:
    sources = retrieve(collection, search_query(question, history), k=k, source=source)
    if not sources:
        return Answer(NO_DOCUMENTS)
    if _use_free_mode(client):
        return quote_answer(question, sources)
    try:
        client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile
        message = client.beta.messages.create(**_request(question, sources, history))
    except TypeError as exc:
        problem = _explain(exc)
        if _use_free_mode(client, problem):
            return quote_answer(question, sources)
        raise problem from exc
    return _finish(message, sources)


def stream_answer(collection, question: str, client: anthropic.Anthropic | None = None,
                  k: int = 4, history: list[Turn] | None = None,
                  source: str | None = None) -> Iterator[tuple[str, object]]:
    """Like answer(), but yields progress: ("sources", list), ("text", piece)..., then ("answer", Answer).

    The final Answer is the one to keep: it has the checked citations, and replaces the text if the
    model declined.
    """
    sources = retrieve(collection, search_query(question, history), k=k, source=source)
    if not sources:
        yield "answer", Answer(NO_DOCUMENTS)
        return
    yield "sources", sources
    if _use_free_mode(client):
        yield "answer", quote_answer(question, sources)
        return
    try:
        client = client or anthropic.Anthropic()
        with client.beta.messages.stream(**_request(question, sources, history)) as stream:
            for piece in stream.text_stream:
                yield "text", piece
            message = stream.get_final_message()
    except TypeError as exc:
        problem = _explain(exc)
        if not _use_free_mode(client, problem):
            raise problem from exc
        yield "answer", quote_answer(question, sources)
        return
    yield "answer", _finish(message, sources)
