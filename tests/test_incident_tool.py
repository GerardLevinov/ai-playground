import pytest
from pydantic import ValidationError

from ai_playground.incident_tool import make_search_tool

INCIDENTS = ["disk full", "db connections"]

VECTORS = {
    "search_document: disk full": [1.0, 0.0],
    "search_document: db connections": [0.0, 1.0],
    "search_query: postgres connections": [0.2, 1.0],  # close to "db connections"
    "search_query: something vague": [1.0, 1.0],  # equally far from both
}


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [VECTORS[text] for text in texts]


def test_returns_matching_incident_texts():
    tool = make_search_tool(FakeEmbedder(), INCIDENTS, min_score=0.6)

    assert tool({"query": "postgres connections"}) == ["db connections"]


def test_returns_empty_list_when_nothing_passes_threshold():
    tool = make_search_tool(FakeEmbedder(), INCIDENTS, min_score=0.8)

    assert tool({"query": "something vague"}) == []


def test_uses_document_and_query_prefixes():
    embedder = FakeEmbedder()
    tool = make_search_tool(embedder, INCIDENTS, min_score=0.6)

    tool({"query": "postgres connections"})

    assert embedder.calls[0] == [
        "search_document: disk full",
        "search_document: db connections",
    ]
    assert embedder.calls[1] == ["search_query: postgres connections"]


def test_missing_query_raises_validation_error():
    tool = make_search_tool(FakeEmbedder(), INCIDENTS, min_score=0.6)

    with pytest.raises(ValidationError):
        tool({})