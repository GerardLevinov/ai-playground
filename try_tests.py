import json

import httpx

from ai_playground.config import get_settings

settings = get_settings()

payload = {
    "model": settings.ollama_model,
    "prompt": "Explain what an AI agent is in 3 sentences.",
    "stream": True,
}

with httpx.stream(
    "POST", f"{settings.ollama_base_url}/api/generate", json=payload, timeout=settings.ollama_timeout
) as response:
    for line in response.iter_lines():
        if not line:
            continue
        last_chunk = json.loads(line)

print(json.dumps(last_chunk, indent=2))

NS = 1_000_000_000

load_seconds = last_chunk["load_duration"] / NS
tokens_per_sec = last_chunk["eval_count"] / (last_chunk["eval_duration"] / NS)

print(f"Load: {load_seconds:.2f}s")
print(f"Generation speed: {tokens_per_sec:.1f} tokens/s")