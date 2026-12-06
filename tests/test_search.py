import math

import pytest

from ai_playground.search import SearchResult, cosine, search


def test_cosine_identical_vectors_is_one():
    assert cosine([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)


def test_cosine_ignores_vector_length():
    assert cosine([1.0, 2.0], [2.0, 4.0]) == pytest.approx(1.0)


def test_cosine_orthogonal_vectors_is_zero():
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_opposite_vectors_is_minus_one():
    assert cosine([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)


def test_cosine_known_angle():
    assert cosine([1.0, 0.0], [1.0, 1.0]) == pytest.approx(math.sqrt(2) / 2)


def test_cosine_zero_vector_raises():
    with pytest.raises(ValueError):
        cosine([0.0, 0.0], [1.0, 0.0])


def test_cosine_different_lengths_raises():
    with pytest.raises(ValueError):
        cosine([1.0, 0.0], [1.0, 0.0, 0.0])


QUERY = [1.0, 0.0]
DOCS = [[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]]  # scores: 1.0, 0.6, 0.0
TEXTS = ["exact", "close", "unrelated"]


def test_search_sorts_by_score_descending():
    results = search(QUERY, list(reversed(DOCS)), list(reversed(TEXTS)))
    assert [r.text for r in results] == ["exact", "close", "unrelated"]


def test_search_returns_search_results_with_scores():
    results = search(QUERY, DOCS, TEXTS, top_k=1)
    assert results == [SearchResult(score=pytest.approx(1.0), text="exact")]


def test_search_top_k_limits_results():
    results = search(QUERY, DOCS, TEXTS, top_k=2)
    assert [r.text for r in results] == ["exact", "close"]


def test_search_min_score_filters_results():
    results = search(QUERY, DOCS, TEXTS, min_score=0.5)
    assert [r.text for r in results] == ["exact", "close"]


def test_search_min_score_boundary_is_inclusive():
    results = search(QUERY, DOCS, TEXTS, min_score=1.0)
    assert [r.text for r in results] == ["exact"]


def test_search_nothing_passes_threshold_returns_empty_list():
    results = search(QUERY, [[0.0, 1.0]], ["unrelated"], min_score=0.5)
    assert results == []


def test_search_mismatched_docs_and_texts_raises():
    with pytest.raises(ValueError):
        search(QUERY, DOCS, TEXTS[:2])