import re

from pydantic import BaseModel, Field

from ai_playground.llm.ollama_client import OllamaClient


class JudgeVerdict(BaseModel):
    reason: str = Field(
        description="Short explanation (2-3 sentences) of the scores, written first."
    )
    faithfulness: int = Field(ge=0, le=1)
    citation: int = Field(ge=0, le=1)
    completeness: int = Field(ge=0, le=1)


JUDGE_PROMPT = """You are a strict evaluator of answers produced by a RAG system for a NOC team.
You are given a Question, the Context that was retrieved, and the Answer.
Judge the Answer using ONLY the Context. Do not use outside knowledge.

Score each criterion as 1 (good) or 0 (bad):

1. faithfulness: every claim in the Answer is supported by the Context.
   Score 0 if the Answer adds any claim, reason, number or advice that is not written
   in the Context, or distorts what the Context says.
2. citation: the [file - section] label at the end of each statement points to the
   section of the Context that really contains that statement.
   Score 0 if a label is wrong or missing.
3. completeness: the Answer includes everything in the Context that is relevant to
   the Question and needed to act correctly. Score 0 if something important is
   missing, or if the Answer is NOT_FOUND although the Context contains a partial answer.

First write the reason, then the three scores.

Question:
{question}

Context:
{context}

Answer:
{answer}
"""


def judge_answer(
    client: OllamaClient, question: str, context: str, answer: str
) -> JudgeVerdict:
    prompt = JUDGE_PROMPT.format(question=question, context=context, answer=answer)
    return client.generate_structured(prompt, JudgeVerdict)

class ClaimCheck(BaseModel):
    claim: str
    says_information_is_missing: bool
    supporting_sentence: str


class ClaimsExtraction(BaseModel):
    claims: list[ClaimCheck]


CLAIMS_PROMPT = """You check whether an Answer is supported by a Context.

Step 1: Split the Answer into small claims, one single fact per claim.
Ignore the [file - section] labels and the word NOT_FOUND.
Step 2: For each claim, copy EXACTLY, word for word, the one sentence from the Context
that supports it. If no sentence in the Context supports the claim, write NONE.
Do not paraphrase. Do not combine sentences.
Step 3: Set says_information_is_missing to true ONLY for a claim that says some
information is not in the Context or is not specified. For such a claim write NONE
as the supporting sentence. All other claims must have it set to false.

Context:
{context}

Answer:
{answer}
"""


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


ABSENCE_PHRASES = (
    "not specif",
    "does not mention",
    "no information",
    "not provided",
    "not stated",
    "not contain",
    "not include",
)


def _is_absence_claim(item: ClaimCheck) -> bool:
    text = item.claim.lower()
    return item.says_information_is_missing and any(
        phrase in text for phrase in ABSENCE_PHRASES
    )

def check_faithfulness(
    client: OllamaClient, context: str, answer: str
) -> tuple[int, list[str]]:
    prompt = CLAIMS_PROMPT.format(context=context, answer=answer)
    extraction = client.generate_structured(prompt, ClaimsExtraction)

    squashed_context = _squash(context)
    unsupported = []
    for item in extraction.claims:
        if _squash(item.claim) in squashed_context:
            continue
        if _is_absence_claim(item):
            continue
        quote = _squash(item.supporting_sentence)
        if quote in ("", "none") or quote not in squashed_context:
            unsupported.append(item.claim)

    score = 0 if unsupported else 1
    return score, unsupported