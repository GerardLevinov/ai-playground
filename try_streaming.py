import time

from ai_playground.llm.ollama_client import OllamaClient, OllamaError

client = OllamaClient()

start = time.perf_counter()
first_token_time = None
stats = None

try:
    for chunk in client.stream_chunks("Explain what an AI agent is in 3 sentences."):
        if first_token_time is None:
            first_token_time = time.perf_counter() - start
        print(chunk.text, end="", flush=True)
        if chunk.stats:
            stats = chunk.stats
except OllamaError as e:
    raise SystemExit(f"Error: {e}")

total_time = time.perf_counter() - start

print("\n")
print(f"Time to first token: {first_token_time:.2f}s")
print(f"Total time:          {total_time:.2f}s")
if stats:
    print(f"Model load time:     {stats.load_seconds:.2f}s")
    print(f"Prompt tokens:       {stats.prompt_eval_count} ({stats.prompt_eval_cached_count} cached)")
    print(f"Generated tokens:    {stats.eval_count}")
    print(f"Generation speed:    {stats.tokens_per_second:.1f} tokens/s")