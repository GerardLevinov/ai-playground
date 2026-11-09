import httpx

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