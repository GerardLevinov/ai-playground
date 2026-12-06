import json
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


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_incidents",
            "description": "Search past incidents similar to a given alert text",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The alert text to search for",
                    }
                },
                "required": ["query"],
            },
        },
    }
]

question = "The deployment is slow today, is it related to something we saw before?"

SYSTEM_PROMPT = (
    "You are an assistant for a NOC team. "
    "Answer only from the results of the search_incidents tool. "
    "If the tool returns no results, say that no similar incidents were found. "
    "You can only search past incidents. Do not offer or claim to do anything else, "
    "such as logging incidents or gathering more details."
)

messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": question},
]
# Step 1: ask the model, giving it the tool
reply = client.chat(messages, tools=TOOLS)
messages.append(reply)

tool_calls = reply.get("tool_calls", [])
if not tool_calls:
    print(reply["content"])
else:
    # Step 2: run each tool the model asked for
    for call in tool_calls:
        name = call["function"]["name"]
        args = call["function"]["arguments"]
        print(f"Model asked for: {name}({args})")
        result = search_incidents(args["query"])
        messages.append(
            {"role": "tool", "tool_name": name, "content": json.dumps(result)}
        )

    # Step 3: let the model answer using the tool results
    final = client.chat(messages, tools=TOOLS)
    print(final["content"])