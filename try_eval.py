from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from ai_playground.llm.ollama_client import OllamaClient, OllamaError


class AlertTriage(BaseModel):
    severity: Literal["critical", "high", "medium", "low"]
    category: Literal["database", "compute", "network", "storage", "application", "cost"]
    summary: str = Field(description="One sentence describing what is happening")
    likely_cause: str = Field(description="Most probable root cause, briefly")


# (alert text, expected category) - synthetic data
CASES = [
    ("RDS PostgreSQL: connections at 98% of max_connections, queries queuing.", "database"),
    ("EBS volume on log-server is 97% full and growing 2GB per hour.", "storage"),
    ("Packet loss of 30% between the two availability zones.", "network"),
    ("AWS daily spend is 4x the baseline, mostly idle GPU instances.", "cost"),
    ("checkout-api returns HTTP 500 on 40% of requests since the last deploy.", "application"),
]
MODELS = ["qwen2.5:7b", "llama3.2:3b"]
RUNS = 3

client = OllamaClient()

for model in MODELS:
    total = 0
    valid = 0
    correct = 0

    for alert, expected in CASES:
        prompt = f"You are an SRE triaging production alerts. Classify this alert:\n{alert}"
        for _ in range(RUNS):
            total += 1
            try:
                result = client.generate_structured(prompt, AlertTriage, model=model)
            except OllamaError as e:
                if not isinstance(e.__cause__, ValidationError):
                    raise
                print(f"  invalid output: {e}")
            else:
                valid += 1
                print(f"  [{expected}] cause: {result.likely_cause}")
                if result.category == expected:
                    correct += 1
                else:
                    print(f"  wrong: expected {expected}, got {result.category}")

    print(f"{model}: valid {valid}/{total}, correct {correct}/{total}\n")