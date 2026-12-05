import json

import httpx

from ai_playground.config import Settings
from ai_playground.llm.ollama_client import OllamaClient


def test_embed_sends_texts_and_returns_vectors():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        body = json.loads(request.content)
        assert body == {"model": "nomic-embed-text", "input": ["a", "b"]}
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0], [0.0, 1.0]]})

    settings = Settings(
        ollama_base_url="http://test", ollama_model="fake", ollama_timeout=5.0
    )
    client = OllamaClient(settings, transport=httpx.MockTransport(handler))

    assert client.embed(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]