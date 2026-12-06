from typing import Protocol

from pydantic import BaseModel

from ai_playground.search import search


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SearchArgs(BaseModel):
    query: str


SEARCH_INCIDENTS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_incidents",
        "description": "Search past incidents similar to a given alert text",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The alert text to search for",
                }
            },
            "required": ["query"],
        },
    },
}


def make_search_tool(
    embedder: Embedder,
    incidents: list[str],
    *,
    min_score: float,
    top_k: int = 3,
):
    doc_vectors = embedder.embed(["search_document: " + text for text in incidents])

    def search_incidents(arguments: dict) -> list[str]:
        args = SearchArgs.model_validate(arguments)
        query_vector = embedder.embed(["search_query: " + args.query])[0]
        results = search(
            query_vector, doc_vectors, incidents, top_k=top_k, min_score=min_score
        )
        return [result.text for result in results]

    return search_incidents