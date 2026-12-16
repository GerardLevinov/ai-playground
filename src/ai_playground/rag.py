from dataclasses import dataclass
from typing import Protocol

from ai_playground.index import Embedder, Hit, Index, retrieve

NOT_FOUND = "NOT_FOUND"
MIN_SCORE = 0.60

SYSTEM_PROMPT = f"""You are an assistant for a NOC team.
Answer the question using only the Context you are given. Do not use any other knowledge.
For every answer, cite the source file and section, for example: [disk-space.md - Mitigation].
If the Context does not contain the answer, reply with exactly: {NOT_FOUND}
If the Context answers only part of the question, answer that part and say what is missing."""


class RagClient(Embedder, Protocol):
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
    ) -> dict: ...


@dataclass(frozen=True)
class Answer:
    text: str
    hits: list[Hit]  # the chunks the model was given

    @property
    def found(self) -> bool:
        return not self.text.startswith(NOT_FOUND)


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for hit in hits:
        chunk = hit.chunk
        blocks.append(f"[{chunk.source} - {chunk.section}]\n{chunk.doc_title}\n{chunk.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    user_prompt = f"Context:\n{build_context(hits)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def answer_question(
    index: Index,
    question: str,
    client: RagClient,
    *,
    top_k: int = 4,
    min_score: float = MIN_SCORE,
) -> Answer:
    hits = retrieve(index, question, client, top_k=top_k, min_score=min_score)
    if not hits:
        return Answer(NOT_FOUND, [])
    message = client.chat(build_messages(question, hits))
    return Answer(message["content"].strip(), hits)