from dataclasses import dataclass, field
from typing import Protocol

from ai_playground.index import Embedder, Hit, Index, retrieve

NOT_FOUND = "NOT_FOUND"
MIN_SCORE = 0.60
MAX_CANDIDATES = 3

SYSTEM_PROMPT = f"""You are an assistant for a NOC team.
Answer the question using only the Context you are given. Do not use any other knowledge.
For every answer, cite the source file and section, for example: [disk-space.md - Mitigation].
Before each mitigation step, state the diagnosis step from the Context that leads to it, if there is one.
If the Context does not contain the answer, reply with exactly: {NOT_FOUND}
"""

class RagClient(Embedder, Protocol):
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
    ) -> dict: ...


def hit_to_dict(hit: Hit) -> dict:
    return {
        "source": hit.chunk.source,
        "section": hit.chunk.section,
        "score": round(hit.score, 3),
    }


@dataclass(frozen=True)
class Answer:
    text: str
    hits: list[Hit]  # the chunks the model was given
    candidates: list[Hit] = field(default_factory=list)  # closest chunks below the threshold

    @property
    def found(self) -> bool:
        return not self.text.startswith(NOT_FOUND)

    def to_dict(self) -> dict:
        if self.found:
            return {
                "match": True,
                "answer": self.text,
                "sources": [hit_to_dict(hit) for hit in self.hits],
            }
        # hits exist only if the model was called, so they tell us who said no.
        reason = "model_declined" if self.hits else "below_threshold"
        low_confidence = self.candidates or self.hits
        return {
            "match": False,
            "reason": reason,
            "low_confidence": [hit_to_dict(hit) for hit in low_confidence],
        }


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
    closest = retrieve(index, question, client, top_k=top_k, min_score=0.0)
    hits = [hit for hit in closest if hit.score >= min_score]
    if not hits:
        return Answer(NOT_FOUND, [], closest[:MAX_CANDIDATES])
    message = client.chat(build_messages(question, hits))
    return Answer(message["content"].strip(), hits)