import time

from ai_playground.llm.ollama_client import OllamaClient, OllamaError

client = OllamaClient()

start = time.perf_counter()
first_token_time = None
try:
    for piece in client.stream("Explain what an AI agent is in 3 sentences."):
        if first_token_time is None:
            first_token_time = time.perf_counter() - start
        print(piece, end="", flush=True)
        
except OllamaError as e:
    print(f"Error occurred: {e}")

total_time = time.perf_counter() - start

print()
print(f"Time to first token: {first_token_time:.2f}s")
print(f"Total time: {total_time:.2f}s")