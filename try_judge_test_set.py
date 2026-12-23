import json
from pathlib import Path

from ai_playground.judge import check_faithfulness, judge_answer
from ai_playground.llm.ollama_client import OllamaClient

# Order: faithfulness, citation, completeness.
HAND_GRADES = {
    3: (1, 1, 0),
    4: (1, 1, 1),
    5: (1, 1, 1),
    7: (0, 1, 0),
    9: (1, 1, 1),
    10: (1, 1, 1),
    14: (1, 1, 0),
}

records = json.loads(Path("answers_test.json").read_text(encoding="utf-8"))
client = OllamaClient()

agree = {"faithfulness v1": 0, "faithfulness v2": 0, "citation": 0, "completeness": 0}

for record in records:
    number = record["number"]
    if number not in HAND_GRADES:
        continue  # NOT_FOUND questions are counted separately

    faith, cite, complete = HAND_GRADES[number]
    verdict = judge_answer(
        client, record["question"], record["context"], record["answer"]
    )
    score, unsupported = check_faithfulness(
        client, record["context"], record["answer"]
    )

    rows = [
        ("faithfulness v1", faith, verdict.faithfulness),
        ("faithfulness v2", faith, score),
        ("citation", cite, verdict.citation),
        ("completeness", complete, verdict.completeness),
    ]

    print(f"\n===== Q{number} =====")
    for name, hand, judge in rows:
        same = hand == judge
        agree[name] += same
        mark = "OK  " if same else "DIFF"
        print(f"{mark} {name:<16} hand={hand} judge={judge}")
    for claim in unsupported:
        print(f"     unsupported claim: {claim}")
    print(f"     v1 reason: {verdict.reason}")

print("\n===== Agreement =====")
for name, count in agree.items():
    print(f"{name:<16} {count}/{len(HAND_GRADES)}")