import json
from pathlib import Path

from ai_playground.judge import check_faithfulness
from ai_playground.llm.ollama_client import OllamaClient

HAND_FAITHFULNESS = [1, 1, 1, 1, 0]

records = json.loads(Path("answers.json").read_text(encoding="utf-8"))
client = OllamaClient()

agree = 0
for number, (record, hand) in enumerate(zip(records, HAND_FAITHFULNESS), start=1):
    score, unsupported = check_faithfulness(
        client, record["context"], record["answer"]
    )
    same = score == hand
    agree += same
    mark = "OK  " if same else "DIFF"
    print(f"{mark} Q{number}: hand={hand} judge={score}")
    for claim in unsupported:
        print(f"      unsupported claim: {claim}")

print(f"\nAgreement: {agree}/{len(HAND_FAITHFULNESS)}")