import httpx
from pydantic import BaseModel, ValidationError

import json
from collections.abc import Iterator

from ai_playground.config import Settings, get_settings


class OllamaError(Exception):
    """Raised when Ollama can't be reached or returns an error."""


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
    def stream(self, prompt: str, model: str | None = None) -> Iterator[str]:
        payload = {
            "model": model or self.settings.ollama_model,
            "prompt": prompt,
            "stream": True,
        }
        try:
            with self._http.stream("POST", "/api/generate", json=payload) as response:
                if response.is_error:
                    response.read()  # in streaming mode the body isn't loaded yet
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    yield chunk["response"]
                    if chunk.get("done"):
                        break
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

    def _post_generate(self, payload: dict) -> str:
        try:
            response = self._http.post("/api/generate", json=payload)
            response.raise_for_status()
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
        return response.json()["response"]