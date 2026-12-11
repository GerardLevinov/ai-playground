import pytest

from ai_playground.index import build_index, load_index, retrieve, save_index
from ai_playground.structured_chunking import StructuredChunk


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return [[float("disk" in t.lower()), float("cpu" in t.lower()), 0.1] for t in texts]


CHUNKS = [
    StructuredChunk("disk.md", 0, "Disk Space", "Mitigation", "Delete old logs."),
    StructuredChunk("cpu.md", 0, "High CPU", "Diagnosis", "Check slow queries."),
]


def test_build_index_embeds_text_with_headers():
    embedder = FakeEmbedder()
    build_index(CHUNKS, embedder)
    assert embedder.calls == [[CHUNKS[0].embed_text, CHUNKS[1].embed_text]]


def test_save_and_load_round_trip(tmp_path):
    index = build_index(CHUNKS, FakeEmbedder())
    path = tmp_path / "index.json"
    save_index(index, path)
    assert load_index(path) == index


def test_retrieve_returns_matching_chunk_with_metadata():
    index = build_index(CHUNKS, FakeEmbedder())
    hits = retrieve(index, "cpu is at 100%", FakeEmbedder(), top_k=1)
    assert hits[0].chunk == CHUNKS[1]


def test_build_index_rejects_empty_list():
    with pytest.raises(ValueError):
        build_index([], FakeEmbedder())