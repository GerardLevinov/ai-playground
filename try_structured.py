import time
from typing import Literal

from pydantic import BaseModel, Field

from ai_playground.llm.ollama_client import OllamaClient


class AlertTriage(BaseModel):
    severity: Literal["critical", "high", "medium", "low"]
    category: Literal["database", "compute", "network", "storage", "application", "cost"]
    summary: str = Field(description="One sentence describing what is happening")
    likely_cause: str = Field(description="Most probable root cause, briefly")


ALERT = """
[CloudWatch ALARM] prod-orders-db (RDS PostgreSQL, db.r6g.xlarge)
CPUUtilization > 90% for 15 minutes (current: 97%)
DatabaseConnections: 480 (baseline ~120)
ReadIOPS normal, WriteIOPS normal
Started 08:42 UTC, shortly after deploy orders-api v2.31.0
"""

PROMPT = f"You are an SRE triaging production alerts. Classify this alert:\n{ALERT}"

client = OllamaClient()

start = time.perf_counter()
result = client.generate_structured(PROMPT, AlertTriage)
elapsed = time.perf_counter() - start

print(result.model_dump_json(indent=2))
print(f"\nseverity is a real attribute: {result.severity!r}")
print(f"took {elapsed:.1f}s")