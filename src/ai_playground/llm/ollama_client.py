import json
from collections.abc import Generator, Iterator
from contextlib import contextmanager

import httpx
from pydantic import BaseModel, ValidationError

from ai_playground.config import Settings, get_settings


class OllamaError(Exception):
    """Raised when Ollama can't be reached or returns an error."""

NANOSECONDS = 1_000_000_000


class GenerationStats(BaseModel):
    total_duration: int = 0
    load_duration: int = 0
    prompt_eval_count: int = 0
    prompt_eval_cached_count: int = 0
    prompt_eval_duration: int = 0
    eval_count: int = 0
    eval_duration: int = 0

    @property
    def load_seconds(self) -> float:
        return self.load_duration / NANOSECONDS

    @property
    def total_seconds(self) -> float:
        return self.total_duration / NANOSECONDS

    @property
    def tokens_per_second(self) -> float:
        if self.eval_duration == 0:
            return 0.0
        return self.eval_count / (self.eval_duration / NANOSECONDS)


class StreamChunk(BaseModel):
    text: str
    stats: GenerationStats | None = None

class OllamaClient:
    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._http = httpx.Client(
            base_url=self.settings.ollama_base_url,
            timeout=httpx.Timeout(self.settings.ollama_timeout, connect=5.0),
            transport=transport,
        )
    def embed(self, texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
        payload = {"model": model, "input": texts}
        with self._translate_errors():
            response = self._http.post("/api/embed", json=payload)
            response.raise_for_status()
        return response.json()["embeddings"]

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
    ) -> dict:
        payload = {
            "model": model or self.settings.ollama_model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        with self._translate_errors():
            response = self._http.post("/api/chat", json=payload)
            response.raise_for_status()
        return response.json()["message"]
    
    def generate(self, prompt: str, model: str | None = None) -> str:
        payload = {
            "model": model or self.settings.ollama_model,
            "prompt": prompt,
            "stream": False,
        }
        return self._post_generate(payload)

    def generate_structured[T: BaseModel](
        self, prompt: str, schema: type[T], model: str | None = None
    ) -> T:
        payload = {
            "model": model or self.settings.ollama_model,
            "prompt": prompt,
            "stream": False,
            "format": schema.model_json_schema(),
            "options": {"temperature": 0},
        }
        raw = self._post_generate(payload)
        try:
            return schema.model_validate_json(raw)
        except ValidationError as e:
            raise OllamaError(
                f"Model output did not match {schema.__name__}: {e}"
            ) from e

    def stream_chunks(
        self, prompt: str, model: str | None = None
    ) -> Iterator[StreamChunk]:
        payload = {
            "model": model or self.settings.ollama_model,
            "prompt": prompt,
            "stream": True,
        }
        with self._translate_errors():
            with self._http.stream("POST", "/api/generate", json=payload) as response:
                if response.is_error:
                    response.read()
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    done = data.get("done", False)
                    yield StreamChunk(
                        text=data["response"],
                        stats=GenerationStats.model_validate(data) if done else None,
                    )
                    if done:
                        break

    def stream(self, prompt: str, model: str | None = None) -> Iterator[str]:
        for chunk in self.stream_chunks(prompt, model):
            yield chunk.text

    def _post_generate(self, payload: dict) -> str:
        with self._translate_errors():
            response = self._http.post("/api/generate", json=payload)
            response.raise_for_status()
        return response.json()["response"]

    @contextmanager
    def _translate_errors(self) -> Generator[None]:
        try:
            yield
        except httpx.ConnectError as e:
            raise OllamaError(
                f"Cannot reach Ollama at {self.settings.ollama_base_url}. Is it running?"
            ) from e
        except httpx.TimeoutException as e:
            raise OllamaError(
                f"Ollama did not respond within {self.settings.ollama_timeout}s"
            ) from e
        except httpx.HTTPStatusError as e:
            raise OllamaError(
                f"Ollama returned {e.response.status_code}: {e.response.text}"
            ) from e