from typing import Literal

from pydantic import BaseModel, ValidationError


class AlertTriage(BaseModel):
    severity: Literal["critical", "high", "medium", "low"]
    summary: str


# Case A: valid
ok = AlertTriage.model_validate_json('{"severity": "high", "summary": "db cpu"}')
print("A:", ok.severity)

# Case B: valid JSON, invalid value
try:
    AlertTriage.model_validate_json('{"severity": "urgent", "summary": "db cpu"}')
except ValidationError as e:
    print("B:", e)

# Case C: not JSON at all
try:
    AlertTriage.model_validate_json("Sure! The database is overloaded.")
except ValidationError as e:
    print("C:", e)