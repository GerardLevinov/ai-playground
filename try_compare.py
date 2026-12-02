import time
from dataclasses import dataclass
from statistics import median

from ai_playground.llm.ollama_client import OllamaClient, OllamaError

PROMPT = "Explain what an AI agent is in 3 sentences."
MODELS = ["qwen2.5:7b", "llama3.2:3b"]
RUNS = 3


@dataclass
class RunResult:
    ttft: float
    total: float
    tokens_per_second: float
    tokens: int


def run_once(client: OllamaClient, model: str, prompt: str) -> RunResult:
    start = time.perf_counter()
    ttft = None
    stats = None
    for chunk in client.stream_chunks(prompt, model=model):
        if ttft is None:
            ttft = time.perf_counter() - start
        if chunk.stats:
            stats = chunk.stats
    total = time.perf_counter() - start
    if ttft is None or stats is None:
        raise OllamaError(f"No complete response from {model}")
    return RunResult(ttft, total, stats.tokens_per_second, stats.eval_count)


def main() -> None:
    client = OllamaClient()
    print(f"{'model':<14}{'TTFT':>8}{'total':>8}{'tok/s':>8}{'tokens':>8}")
    for model in MODELS:
        run_once(client, model, f"[warm-up] {PROMPT}")  # warm-up
        results = [run_once(client, model, f"[run {i}] {PROMPT}") for i in range(RUNS)]
        print(
            f"{model:<14}"
            f"{median(r.ttft for r in results):>7.2f}s"
            f"{median(r.total for r in results):>7.2f}s"
            f"{median(r.tokens_per_second for r in results):>8.1f}"
            f"{median(r.tokens for r in results):>8.0f}"
        )


if __name__ == "__main__":
    try:
        main()
    except OllamaError as e:
        raise SystemExit(f"Error: {e}")