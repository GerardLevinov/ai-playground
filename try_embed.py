import math

from ai_playground.llm.ollama_client import OllamaClient


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.hypot(*a) * math.hypot(*b))


TEXTS = [
    "Database CPU is at 97%",                  # the query
    "RDS instance is under heavy processor load",
    "Database backup completed successfully",
    "The AWS bill doubled this month",
]

prefixed = ["search_query: " + TEXTS[0]]
prefixed += ["search_document: " + text for text in TEXTS[1:]]
vectors = OllamaClient().embed(prefixed)

print(f"vector length: {len(vectors[0])}\n")

for text, vector in zip(TEXTS[1:], vectors[1:]):
    print(f"{cosine(vectors[0], vector):.3f}  {text}")