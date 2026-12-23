import json
from pathlib import Path

from ai_playground.documents import load_documents
from ai_playground.index import load_or_build
from ai_playground.llm.ollama_client import OllamaClient
from ai_playground.rag import answer_question, build_context

# Test set: questions the judge was NOT tuned on. Keys match the eval file.
QUESTIONS = {
    3: 'New clients can\'t connect to the database and I see "too many clients" errors, what is going on?',
    4: "The disk is almost full, how do I find out what is eating the space?",
    5: "The database CPU is pegged, how do I find which query is causing it?",
    7: "We're out of DB connections, how do I free some up quickly?",
    9: "The release went red, where do I look first?",
    10: "What kind of errors would tell me a server ran out of storage?",
    11: "Who can access the database?",
    12: "How can I run SQL query on a certain database?",
    13: 'How can I search for an on-call for "Payments" team?',
    14: "A deployment failed, how do I roll it back and who has to approve the rollback?",
}

client = OllamaClient()
index = load_or_build(load_documents(Path("runbooks")), Path("index.json"), client)

records = []
for number, question in QUESTIONS.items():
    result = answer_question(index, question, client)
    context = build_context(result.hits)
    records.append(
        {"number": number, "question": question, "context": context, "answer": result.text}
    )
    print(f"\n========== {number} ==========\nQ: {question}\n")
    print(f"--- Context ---\n{context}\n\n--- Answer ---\n{result.text}")

Path("answers_test.json").write_text(json.dumps(records, indent=2), encoding="utf-8")