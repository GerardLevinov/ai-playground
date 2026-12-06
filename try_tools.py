import math

from ai_playground.llm.ollama_client import OllamaClient


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.hypot(*a) * math.hypot(*b))


PAST_INCIDENTS = [
    "RDS instance is under heavy processor load",
    "Application cannot get a database connection, pool exhausted",
    "Jenkins build failed because of a flaky integration test",
    "Disk usage on the logging server reached 95%",
    "AWS bill doubled because of forgotten EC2 instances",
    "API latency spiked after a bad deployment",
    "Database backup completed successfully",
    "Too many open connections to PostgreSQL",
]

MIN_SCORE = 0.60

client = OllamaClient()

doc_vectors = client.embed(["search_document: " + text for text in PAST_INCIDENTS])


def search_incidents(query: str) -> list[str]:
    query_vector = client.embed(["search_query: " + query])[0]
    scored = [
        (cosine(query_vector, vector), text)
        for vector, text in zip(doc_vectors, PAST_INCIDENTS)
    ]
    scored.sort(reverse=True)


    return [text for score, text in scored[:3] if score >= MIN_SCORE]


for query in [
    "Postgres running out of connections",
    "Postgres is running out of available connections",
    "The coffee machine in the office is broken",
]:
    print(query, "->", search_incidents(query))