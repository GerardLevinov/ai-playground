import json
from pathlib import Path

from ai_playground.judge import check_faithfulness, judge_answer
from ai_playground.llm.ollama_client import OllamaClient

CRITERIA = ["faithfulness", "citation", "completeness"]

# Hand grades. Faithfulness and citation: Gerard. Completeness: Claude.
HAND_GRADES = [
    {"faithfulness": 1, "citation": 1, "completeness": 1},
    {"faithfulness": 1, "citation": 1, "completeness": 0},
    {"faithfulness": 1, "citation": 1, "completeness": 0},
    {"faithfulness": 1, "citation": 1, "completeness": 1},
    {"faithfulness": 0, "citation": 1, "completeness": 0},
]

records = json.loads(Path("answers.json").read_text(encoding="utf-8"))
client = OllamaClient()

agree = 0
total = 0
results = []

for number, (record, hand) in enumerate(zip(records, HAND_GRADES), start=1):
    verdict = judge_answer(
        client, record["question"], record["context"], record["answer"]
    )
    faithfulness, unsupported = check_faithfulness(
        client, record["context"], record["answer"]
    )

    scores = verdict.model_dump()
    scores["faithfulness"] = faithfulness
    scores["unsupported_claims"] = unsupported
    results.append({"question": number, "hand": hand, "judge": scores})

    print(f"\n===== Q{number} =====")
    for name in CRITERIA:
        hand_score = hand[name]
        judge_score = scores[name]
        same = hand_score == judge_score
        agree += same
        total += 1
        mark = "OK  " if same else "DIFF"
        print(f"{mark} {name:<13} hand={hand_score} judge={judge_score}")
    print(f"Judge reason: {verdict.reason}")
    for claim in unsupported:
        print(f"Unsupported: {claim}")

print(f"\nAgreement: {agree}/{total}")
Path("judge_results.json").write_text(
    json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
)