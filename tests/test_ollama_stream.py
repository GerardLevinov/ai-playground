import json

import httpx
import pytest

from ai_playground.config import Settings
from ai_playground.llm.ollama_client import OllamaClient, OllamaError

SETTINGS = Settings(
    ollama_base_url="http://test",
    ollama_model="test-model",
    ollama_timeout=5.0,
)


def make_client(handler) -> OllamaClient:
    return OllamaClient(settings=SETTINGS, transport=httpx.MockTransport(handler))


def test_stream_yields_pieces_in_order():
    body = (
        '{"response": "Hello", "done": false}\n'
        '{"response": " world", "done": false}\n'
        '{"response": "", "done": true}\n'
    )
    client = make_client(lambda request: httpx.Response(200, content=body))

    assert "".join(client.stream("hi")) == "Hello world"


def test_stream_sends_correct_payload():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, content='{"response": "", "done": true}\n')

    list(make_client(handler).stream("hi"))

    assert seen["stream"] is True
    assert seen["prompt"] == "hi"
    assert seen["model"] == "test-model"


def test_stream_raises_ollama_error_on_http_error():
    client = make_client(lambda request: httpx.Response(500, text="boom"))

    with pytest.raises(OllamaError, match="500"):
        list(client.stream("hi"))


def test_stream_raises_ollama_error_when_unreachable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(OllamaError, match="Cannot reach Ollama"):
        list(make_client(handler).stream("hi"))

def test_stream_chunks_final_chunk_carries_stats():
    body = (
        '{"response": "Hi", "done": false}\n'
        '{"response": "", "done": true, "eval_count": 50, "eval_duration": 500000000}\n'
    )
    client = make_client(lambda request: httpx.Response(200, content=body))

    chunks = list(client.stream_chunks("hi"))

    assert chunks[0].stats is None
    assert chunks[-1].stats is not None
    assert chunks[-1].stats.eval_count == 50
    assert chunks[-1].stats.tokens_per_second == 100.0