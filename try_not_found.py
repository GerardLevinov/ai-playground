import json
from pathlib import Path

from ai_playground.documents import load_documents
from ai_playground.index import load_or_build
from ai_playground.llm.ollama_client import OllamaClient
from ai_playground.rag import answer_question

QUESTIONS = [
    "The disk is almost full, how do I find out what is eating the space?",
    "Who can access the database?",
    "How can I run SQL query on a certain database?",
]

client = OllamaClient()
index = load_or_build(load_documents(Path("runbooks")), Path("index.json"), client)

for question in QUESTIONS:
    print(f"\nQ: {question}")
    print(json.dumps(answer_question(index, question, client).to_dict(), indent=2))