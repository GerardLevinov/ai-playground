import json
import sys
from pathlib import Path

from ai_playground.judge import CLAIMS_PROMPT, ClaimsExtraction
from ai_playground.llm.ollama_client import OllamaClient

number = int(sys.argv[1])
records = json.loads(Path("answers.json").read_text(encoding="utf-8"))
record = records[number - 1]

client = OllamaClient()
prompt = CLAIMS_PROMPT.format(context=record["context"], answer=record["answer"])
extraction = client.generate_structured(prompt, ClaimsExtraction)

for item in extraction.claims:
    print(f"CLAIM:   {item.claim}")
    print(f"MISSING: {item.says_information_is_missing}")
    print(f"QUOTE:   {item.supporting_sentence}\n")