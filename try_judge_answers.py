import json
from pathlib import Path

from ai_playground.documents import load_documents
from ai_playground.index import load_or_build
from ai_playground.llm.ollama_client import OllamaClient
from ai_playground.rag import answer_question, build_context

QUESTIONS = [
    "There are errors after a new release, what can I do?",
    "I got an alert that database X is at 90% cpu usage, how long should I wait before paging someone?",
    "One query is burning all the CPU right now, what can I do about it?",
    "I cleaned what I could and the disk is still filling up, who do I call?",
    "Postgres is out of connections, how do I free them and what should max_connections be set to?",
]

client = OllamaClient()
index = load_or_build(load_documents(Path("runbooks")), Path("index.json"), client)

records = []
for number, question in enumerate(QUESTIONS, start=1):
    result = answer_question(index, question, client)
    context = build_context(result.hits)
    records.append({"question": question, "context": context, "answer": result.text})
    print(f"\n========== {number} ==========\nQ: {question}\n")
    print(f"--- Context ---\n{context}\n\n--- Answer ---\n{result.text}")

Path("answers.json").write_text(json.dumps(records, indent=2), encoding="utf-8")