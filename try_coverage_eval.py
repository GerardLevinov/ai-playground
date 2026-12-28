import json
from pathlib import Path

from ai_playground.coverage import check_item
from ai_playground.documents import load_documents
from ai_playground.index import load_or_build
from ai_playground.llm.ollama_client import OllamaClient
from ai_playground.rag import answer_question

RUNS = 3

client = OllamaClient()
index = load_or_build(load_documents(Path("runbooks")), Path("index.json"), client)
entries = json.loads(Path("must_have.json").read_text(encoding="utf-8"))

records = []
total_found = 0
total_items = 0

for number, entry in enumerate(entries, start=1):
    for run in range(1, RUNS + 1):
        answer = answer_question(index, entry["question"], client).text
        found = [check_item(client, item, answer) for item in entry["items"]]
        total_found += sum(found)
        total_items += len(found)
        records.append({"question": number, "run": run, "answer": answer, "found": found})
        print(f"Q{number} run {run}: {sum(found)}/{len(found)}")

print(f"\nTotal: {total_found}/{total_items}")
Path("coverage_results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")