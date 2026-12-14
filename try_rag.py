from pathlib import Path

from ai_playground.documents import load_documents
from ai_playground.index import load_or_build
from ai_playground.llm.ollama_client import OllamaClient
from ai_playground.rag import answer_question

QUESTIONS = [
    # answerable
    "Postgres is refusing new connections, what should I check?",
    # partial: the phone number is probably not in the runbooks
    "The server is running out of disk space. What should I do, and what is the on-call phone number?",
    # not answerable
    "How do I bake a chocolate cake?",
]

client = OllamaClient()
index = load_or_build(load_documents(Path("runbooks")), Path("index.json"), client)

for question in QUESTIONS:
    answer = answer_question(index, question, client)
    print(f"\nQ: {question}")
    print(answer.text)
    for hit in answer.hits:
        print(f"  retrieved: {hit.score:.3f}  {hit.chunk.source} - {hit.chunk.section}")