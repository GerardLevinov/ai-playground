from ai_playground.index import Hit


def find_rank(hits: list[Hit], source: str, section: str) -> int | None:
    """Position (1 = best) of the expected chunk, or None if it was not retrieved."""
    for rank, hit in enumerate(hits, start=1):
        if hit.chunk.source == source and hit.chunk.section == section:
            return rank
    return None


def hit_rate(ranks: list[int | None], k: int) -> float:
    found = [rank for rank in ranks if rank is not None and rank <= k]
    return len(found) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None], k: int) -> float:
    total = sum(1 / rank for rank in ranks if rank is not None and rank <= k)
    return total / len(ranks)