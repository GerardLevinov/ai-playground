import json

import httpx
import pytest

from ai_playground.config import Settings
from ai_playground.llm.ollama_client import OllamaClient, OllamaError

SETTINGS = Settings(
    ollama_base_url="http://ollama.test",
    ollama_model="test-model",
    ollama_timeout=5.0,
)


def make_client(handler) -> OllamaClient:
    return OllamaClient(settings=SETTINGS, transport=httpx.MockTransport(handler))


def test_generate_sends_correct_request_and_returns_text():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/generate"
        body = json.loads(request.content)
        assert body == {"model": "test-model", "prompt": "hi", "stream": False}
        return httpx.Response(200, json={"response": "hello"})

    assert make_client(handler).generate("hi") == "hello"


def test_model_argument_overrides_default():
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["model"] == "other-model"
        return httpx.Response(200, json={"response": "ok"})

    make_client(handler).generate("hi", model="other-model")


def test_server_error_raises_ollama_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    with pytest.raises(OllamaError, match="500"):
        make_client(handler).generate("hi")


def test_connection_failure_raises_ollama_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(OllamaError, match="Cannot reach"):
        make_client(handler).generate("hi")