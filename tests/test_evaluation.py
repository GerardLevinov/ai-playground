import pytest

from ai_playground.evaluation import find_rank, hit_rate, mean_reciprocal_rank
from ai_playground.index import Hit
from ai_playground.structured_chunking import StructuredChunk

RANKS = [1, 3, None, 4]


def test_find_rank():
    chunk = StructuredChunk(source="a.md", index=0, doc_title="A", section="Diagnosis", text="x")
    hits = [Hit(0.9, chunk)]
    assert find_rank(hits, "a.md", "Diagnosis") == 1
    assert find_rank(hits, "a.md", "Mitigation") is None


def test_hit_rate_depends_on_k():
    assert hit_rate(RANKS, k=3) == 0.5
    assert hit_rate(RANKS, k=4) == 0.75


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank(RANKS, k=3) == pytest.approx((1 + 1 / 3) / 4)