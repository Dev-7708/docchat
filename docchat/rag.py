"""Retrieval-augmented generation: find the most relevant chunks, then ask Claude to answer from them."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import anthropic

from .rerank import best_first

MODEL = os.environ.get("DOCCHAT_MODEL", "claude-opus-5-5")
CANDIDATES = 10  # how many vector search results the reranker looks at
EFFORT = os.environ.get("DOCCHAT_EFFORT", "low")  # Q&A over short context does well at low effort

SYSTEM_PROMPT = """You answer questions using only the numbered sources provided.
- Cite every claim with its source number in square brackets, like [1] or [2][3].
- If the sources do not contain the answer, say "I couldn't find that in the documents." Do not guess.
- Be concise: a few sentences or a short list."""


class MissingCredentials(RuntimeError):
    """No Claude API credentials were found."""


@dataclass
class Source:
    number: int
    source: str
    page: int
    text: str
    distance: float


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)  # cited numbers that match no source


def retrieve(collection, question: str, k: int = 4, rerank: bool = True) -> list[Source]:
    """Return the k most relevant chunks: vector search finds candidates, then a reranker orders them."""
    total = collection.count()
    if total == 0:
        return []
    wanted = max(k, CANDIDATES) if rerank else k
    result = collection.query(query_texts=[question], n_results=min(wanted, total))
    found = list(zip(result["documents"][0], result["metadatas"][0], result["distances"][0]))
    if rerank:
        found = [found[i] for i in best_first(question, [text for text, _, _ in found])]
    return [Source(number=n, source=meta["source"], page=meta["page"], text=text, distance=distance)
            for n, (text, meta, distance) in enumerate(found[:k], start=1)]


def build_prompt(question: str, sources: list[Source]) -> str:
    blocks = "\n\n".join(f"[{s.number}] ({s.source}, page {s.page})\n{s.text}" for s in sources)
    return f"Sources:\n\n{blocks}\n\nQuestion: {question}"


def find_invalid_citations(text: str, sources: list[Source]) -> list[int]:
    """Return citation numbers in the answer that do not match any source we sent."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    return sorted(cited - {s.number for s in sources})


def answer(collection, question: str, client: anthropic.Anthropic | None = None, k: int = 4) -> Answer:
    sources = retrieve(collection, question, k=k)
    if not sources:
        return Answer("No documents have been added yet. Ingest a PDF first.")

    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile
    request = dict(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM_PROMPT,
        output_config={"effort": EFFORT},
        # If a safety classifier declines, the API retries on a suitable fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": build_prompt(question, sources)}],
    )
    try:
        response = client.beta.messages.create(**request)
    except TypeError as exc:  # the SDK raises TypeError when it finds no API key or login
        if "authentication" not in str(exc):
            raise
        raise MissingCredentials("No Claude API credentials found. Set ANTHROPIC_API_KEY and try again.") from exc
    if response.stop_reason == "refusal":
        return Answer("The model declined to answer this question.", sources)
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    return Answer(text, sources, find_invalid_citations(text, sources))
