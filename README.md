# ai-playground

A small, fully local RAG (retrieval-augmented generation) system over synthetic NOC runbooks, built to learn how to build **and evaluate** LLM systems end to end. It answers operational questions ("what do I do when the disk is almost full?") using only the runbooks, cites its sources, and says `NOT_FOUND` when the runbooks do not contain the answer.

Everything runs locally: `qwen2.5:7b` for generation and `nomic-embed-text` for embeddings, served by Ollama on a single RTX 3070 (8 GB). The runbooks are synthetic; no company data is used.

## Why this project

Most RAG demos stop at "it returned an answer". The goal here was the part after that: measuring whether retrieval finds the right text, whether the model stays inside the context, and whether an automatic judge can be trusted. Several design decisions below were made from measurements, and some of them turned out to be wrong the first time.

## How it works

```
runbooks/*.md -> structure chunking -> embeddings -> index.json
question -> embedding -> cosine similarity -> threshold + top-k -> prompt -> LLM -> answer + sources
```

- **Chunking by structure.** Each runbook has a title and sections (Symptoms, Diagnosis, Mitigation, Escalation). Each section is one chunk (16 chunks from 4 runbooks). The text that is embedded includes the runbook title and section name, because without the title a question about "CPU" returned the wrong runbook (the word appears only in the title).
- **Retrieval.** Cosine similarity over `nomic-embed-text` vectors, `top_k = 4`, minimum score `0.60`. The index is cached in JSON and rebuilt when the documents change (sha256).
- **Generation.** The prompt allows only the given context, requires a citation like `[disk-space.md - Mitigation]`, and requires the exact reply `NOT_FOUND` when the context has no answer. When nothing passes the threshold, the model is not called at all.
- **Output.** `Answer.to_dict()` returns either a match with answer and sources, or `match=false` with a reason (`below_threshold` or `model_declined`).

## Results

All sets are small. Treat the numbers as indications, not benchmarks.

**Retrieval (12 answerable questions):**

| top_k | Hit rate | MRR |
|---|---|---|
| 3 | 0.92 | 0.78 |
| 4 | 1.00 | 0.80 |

The k=4 result is optimistic: each runbook has only 4 sections.

**Threshold calibration (12 answerable + 3 unanswerable questions):**

| min score | hit@3 | hit@4 | unanswerable blocked |
|---|---|---|---|
| 0.60 | 0.92 | 1.00 | 2 of 3 |
| 0.62 | 0.83 | 0.83 | 3 of 3 |

I kept 0.60: for a NOC engineer who checks sources, hiding an existing answer is worse than showing an imperfect one. The threshold was chosen on the same questions it was measured on.

**Chunking comparison (6 questions, answer found in top-1 / top-3):** fixed-size 3/6 and 5/6; structure + title 3/6 and 5/6; structure without title 1/6 and 5/6. No winner between fixed-size and structure on this sample; the title in the embedded text clearly matters.

## Evaluating the answers (LLM-as-a-judge)

Five generated answers were graded *before* looking at any judge score: faithfulness and citation by me, completeness by Claude (an AI assistant). Then a judge was built and compared against these reference grades.

- **Judge v1** (one prompt, three criteria, same model as the generator): 11/15 agreement with the reference grades. It missed an invented sentence in one answer, which is the worst kind of error for a faithfulness check.
- **Faithfulness v2.** The model splits the answer into claims and quotes the context sentence that supports each one; **code** then checks that the quote really exists in the context. This removed the dependence on the model's own verdict. It reached 5/5 after four iterations; each iteration fixed a loophole found in the previous one (for example, the model labelling an invented claim as "information is missing").

The 5/5 is optimistic: the judge was tuned and measured on the same 5 questions. They are therefore treated as a tuning set, and the frozen judge was tested separately on unseen questions (below).

### Judge on unseen questions

The judge was frozen, then run on 10 questions it was not tuned on.
The 3 unanswerable questions all returned NOT_FOUND (the retrieval threshold had
been calibrated on these questions, so this is not an independent test). The other
7 were graded by Claude before the judge ran; I confirmed the two borderline cases.

| Check | Agreement |
|---|---|
| Faithfulness v1 (single prompt) | 6/7 |
| Faithfulness v2 (claims + quote check) | 5/7 |
| Citation | 7/7 |
| Completeness | 4/7 |

Only one answer contained an unsupported claim. v2 caught it, with 2 false
alarms; v1 missed it by scoring every answer as faithful. No answer had a wrong
citation, so 7/7 does not show that the judge can detect one. Completeness is
not reliable yet. v2 is useful for flagging answers for human review, not as a
final verdict.

## Limitations

- The judge uses the same model that wrote the answers (self-preference is possible and untested).
- A quote that exists in the context proves the sentence exists, not that it supports the claim.
- Absence claims ("the context does not say...") cannot be quoted, so they are handled by a phrase list, which is brittle.
- Citations written by the model are not reliable: it sometimes cites the wrong section.
- Small samples everywhere; the same prompt gives differently worded answers between runs.
- Sections that are very long would need splitting inside a section.

## Running it

Requires Ollama with `qwen2.5:7b` and `nomic-embed-text` pulled, and a `.env` (see `.env.example`).

```bash
uv sync
uv run pytest
uv run python try_rag.py
```

## Layout

- `src/ai_playground/` - client, chunking, index, retrieval, `rag.py`, `evaluation.py`, `judge.py`
- `runbooks/` - synthetic runbooks
- `tests/` - unit tests
- `try_*.py` - manual experiments and evaluations