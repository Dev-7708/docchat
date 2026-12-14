"""Retrieval-augmented generation: find the most relevant chunks, then ask Claude to answer from them."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import anthropic

MODEL = os.environ.get("DOCCHAT_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("DOCCHAT_EFFORT", "low")  # Q&A over short context does well at low effort

SYSTEM_PROMPT = """You answer questions using only the numbered sources provided.
- Cite every claim with its source number in square brackets, like [1] or [2][3].
- If the sources do not contain the answer, say "I couldn't find that in the documents." Do not guess.
- Be concise: a few sentences or a short list."""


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


def retrieve(collection, question: str, k: int = 4) -> list[Source]:
    """Return the k chunks whose embeddings are closest to the question."""
    if collection.count() == 0:
        return []
    result = collection.query(query_texts=[question], n_results=min(k, collection.count()))
    return [
        Source(number=i, source=meta["source"], page=meta["page"], text=doc, distance=dist)
        for i, (doc, meta, dist) in enumerate(
            zip(result["documents"][0], result["metadatas"][0], result["distances"][0]), start=1)
    ]


def build_prompt(question: str, sources: list[Source]) -> str:
    blocks = "\n\n".join(f"[{s.number}] ({s.source}, page {s.page})\n{s.text}" for s in sources)
    return f"Sources:\n\n{blocks}\n\nQuestion: {question}"


def answer(collection, question: str, client: anthropic.Anthropic | None = None, k: int = 4) -> Answer:
    sources = retrieve(collection, question, k=k)
    if not sources:
        return Answer("No documents have been added yet. Ingest a PDF first.")

    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=4000,
        system=SYSTEM_PROMPT,
        output_config={"effort": EFFORT},
        # If a safety classifier declines, the API retries on a suitable fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": build_prompt(question, sources)}],
    )
    if response.stop_reason == "refusal":
        return Answer("The model declined to answer this question.", sources)
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    return Answer(text, sources)
