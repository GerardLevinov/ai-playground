from pathlib import Path

from ai_playground.documents import load_documents
from ai_playground.index import load_or_build
from ai_playground.llm.ollama_client import OllamaClient
from ai_playground.rag import answer_question

QUESTIONS = [
    "Who can access the database?",
]

client = OllamaClient()
index = load_or_build(load_documents(Path("runbooks")), Path("index.json"), client)

for question in QUESTIONS:
    answer = answer_question(index, question, client)
    print(f"\nQ: {question}")
    print(answer.text)
    for hit in answer.hits:
        print(f"  retrieved: {hit.score:.3f}  {hit.chunk.source} - {hit.chunk.section}")