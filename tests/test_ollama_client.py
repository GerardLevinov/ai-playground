import json

import httpx
import pytest

from ai_playground.config import Settings
from ai_playground.llm.ollama_client import OllamaClient, OllamaError

from typing import Literal

from pydantic import BaseModel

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

class Triage(BaseModel):
    severity: Literal["high", "low"]
    summary: str


def structured_response(data: dict) -> httpx.Response:
    # Ollama returns the model's JSON *as a string* inside "response"
    return httpx.Response(200, json={"response": json.dumps(data)})


def test_generate_structured_returns_validated_model():
    def handler(request: httpx.Request) -> httpx.Response:
        return structured_response({"severity": "high", "summary": "db cpu"})

    result = make_client(handler).generate_structured("x", Triage)

    assert isinstance(result, Triage)
    assert result.severity == "high"


def test_generate_structured_schema_mismatch_raises_ollama_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return structured_response({"severity": "severe", "summary": "db cpu"})

    with pytest.raises(OllamaError, match="did not match Triage"):
        make_client(handler).generate_structured("x", Triage)


def test_generate_structured_sends_schema_and_zero_temperature():
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return structured_response({"severity": "low", "summary": "ok"})

    make_client(handler).generate_structured("x", Triage)

    body = sent[0]
    assert body["format"] == Triage.model_json_schema()
    assert body["options"] == {"temperature": 0}
    assert body["stream"] is False        
    
def test_generate_structured_non_json_output_raises_ollama_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"response": "Sure! Here is the triage: the database is overloaded."}
        )

    with pytest.raises(OllamaError, match="did not match Triage"):
        make_client(handler).generate_structured("x", Triage)