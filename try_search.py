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

NEW_ALERT = "Postgres is running out of available connections"

client = OllamaClient()

doc_vectors = client.embed(["search_document: " + text for text in PAST_INCIDENTS])
query_vector = client.embed(["search_query: " + NEW_ALERT])[0]

scores = [
    (cosine(query_vector, vector), text)
    for vector, text in zip(doc_vectors, PAST_INCIDENTS)
]

MIN_SCORE = 0.65

scores.sort(reverse=True)

relevant = [(score, text) for score, text in scores[:3] if score >= MIN_SCORE]

print(f"New alert: {NEW_ALERT}\n")
if not relevant:
    print("No relevant past incidents found")
else:
    for score, text in relevant:
        print(f"{score:.3f}  {text}")

for score, text in scores[:3]:
    print(f"{score:.3f}  {text}")