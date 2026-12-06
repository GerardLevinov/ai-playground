import math
from collections.abc import Sequence
from dataclasses import dataclass


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.hypot(*a)
    norm_b = math.hypot(*b)
    if norm_a == 0 or norm_b == 0:
        raise ValueError("cosine is undefined for a zero vector")
    return dot / (norm_a * norm_b)


@dataclass(frozen=True)
class SearchResult:
    score: float
    text: str


def search(
    query_vector: Sequence[float],
    doc_vectors: Sequence[Sequence[float]],
    texts: Sequence[str],
    *,
    top_k: int = 3,
    min_score: float = 0.0,
) -> list[SearchResult]:
    scored = [
        SearchResult(cosine(query_vector, vector), text)
        for vector, text in zip(doc_vectors, texts, strict=True)
    ]
    scored.sort(key=lambda result: result.score, reverse=True)
    return [result for result in scored[:top_k] if result.score >= min_score]