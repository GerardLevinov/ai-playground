from ai_playground.llm.ollama_client import OllamaClient
from ai_playground.search import search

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
MIN_SCORE = 0.60

client = OllamaClient()

doc_vectors = client.embed(["search_document: " + text for text in PAST_INCIDENTS])
query_vector = client.embed(["search_query: " + NEW_ALERT])[0]

print(f"New alert: {NEW_ALERT}\n")

print("All top 3 (no threshold):")
for result in search(query_vector, doc_vectors, PAST_INCIDENTS, top_k=3):
    print(f"  {result.score:.3f}  {result.text}")

print(f"\nRelevant (min_score={MIN_SCORE}):")
relevant = search(query_vector, doc_vectors, PAST_INCIDENTS, top_k=3, min_score=MIN_SCORE)
if not relevant:
    print("  No relevant past incidents found")
for result in relevant:
    print(f"  {result.score:.3f}  {result.text}")