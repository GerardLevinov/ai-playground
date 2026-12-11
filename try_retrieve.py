from pathlib import Path

from ai_playground.documents import load_documents
from ai_playground.index import load_or_build, retrieve
from ai_playground.llm.ollama_client import OllamaClient

ANSWERABLE = [
    "Postgres is refusing new connections, what should I check?",
    "The database CPU is at 100 percent, how do I mitigate it?",
    "The server is running out of disk space",
    "The release broke production, who do I escalate to?",
]
NOT_ANSWERABLE = [
    "How do I renew an expired TLS certificate?",
    "Kafka consumer lag keeps growing",
    "How do I bake a chocolate cake?",
]

MIN_SCORE = 0.60

client = OllamaClient()
documents = load_documents(Path("runbooks"))
index = load_or_build(documents, Path("index.json"), client)

for label, questions in [("ANSWERABLE", ANSWERABLE), ("NOT ANSWERABLE", NOT_ANSWERABLE)]:
    print(f"\n=== {label} ===")
    for question in questions:
        print(f"\n{question}")
        hits = retrieve(index, question, client, top_k=3, min_score=MIN_SCORE)
        if not hits:
            print("  Not found")
        for hit in hits:
            print(f"  {hit.score:.3f}  {hit.chunk.source} / {hit.chunk.section}")