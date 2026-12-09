import pytest

from ai_playground.chunking import Chunk, chunk_documents, chunk_text
from ai_playground.documents import Document


def test_short_text_is_one_chunk():
    assert chunk_text("hello", size=10, overlap=2) == ["hello"]


def test_neighbors_share_the_overlap():
    assert chunk_text("abcdefghij", size=4, overlap=1) == ["abcd", "defg", "ghij"]


def test_empty_text_has_no_chunks():
    assert chunk_text("") == []


@pytest.mark.parametrize("size, overlap", [(0, 0), (4, 4), (4, -1)])
def test_invalid_settings_raise(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("abc", size=size, overlap=overlap)


def test_chunks_remember_source_and_position():
    chunks = chunk_documents([Document("a.md", "abcdef")], size=4, overlap=1)

    assert chunks == [Chunk("a.md", 0, "abcd"), Chunk("a.md", 1, "def")]