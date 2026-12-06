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

MESSAGES = [{"role": "user", "content": "hi"}]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_incidents",
            "description": "Search past incidents",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
]


def make_client(handler) -> OllamaClient:
    return OllamaClient(settings=SETTINGS, transport=httpx.MockTransport(handler))


def test_chat_sends_correct_request_and_returns_message():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert body == {"model": "test-model", "messages": MESSAGES, "stream": False}
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "hello"}, "done": True},
        )

    result = make_client(handler).chat(MESSAGES)

    assert result == {"role": "assistant", "content": "hello"}


def test_chat_sends_tools_when_given():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["tools"] == TOOLS
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "ok"}})

    make_client(handler).chat(MESSAGES, tools=TOOLS)


@pytest.mark.parametrize("empty_tools", [None, []])
def test_chat_omits_tools_key_when_none_or_empty(empty_tools):
    def handler(request: httpx.Request) -> httpx.Response:
        assert "tools" not in json.loads(request.content)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "ok"}})

    make_client(handler).chat(MESSAGES, tools=empty_tools)


def test_chat_returns_tool_calls_from_model():
    tool_call = {
        "function": {
            "name": "search_incidents",
            "arguments": {"query": "slow deployment"},
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [tool_call],
                }
            },
        )

    result = make_client(handler).chat(MESSAGES, tools=TOOLS)

    assert result["tool_calls"] == [tool_call]


def test_chat_model_argument_overrides_default():
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["model"] == "other-model"
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "ok"}})

    make_client(handler).chat(MESSAGES, model="other-model")


def test_chat_server_error_raises_ollama_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    with pytest.raises(OllamaError, match="500"):
        make_client(handler).chat(MESSAGES)


def test_chat_connection_failure_raises_ollama_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(OllamaError, match="Cannot reach"):
        make_client(handler).chat(MESSAGES)


def test_chat_timeout_raises_ollama_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    with pytest.raises(OllamaError, match="did not respond"):
        make_client(handler).chat(MESSAGES)