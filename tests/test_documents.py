import pytest

from ai_playground.documents import Document, load_documents


def test_loads_markdown_files_sorted_by_name(tmp_path):
    (tmp_path / "b.md").write_text("second", encoding="utf-8")
    (tmp_path / "a.md").write_text("first", encoding="utf-8")

    assert load_documents(tmp_path) == [
        Document("a.md", "first"),
        Document("b.md", "second"),
    ]


def test_ignores_other_file_types(tmp_path):
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")

    assert load_documents(tmp_path) == []


def test_skips_empty_files(tmp_path):
    (tmp_path / "empty.md").write_text("  \n", encoding="utf-8")

    assert load_documents(tmp_path) == []


def test_missing_directory_raises(tmp_path):
    with pytest.raises(ValueError):
        load_documents(tmp_path / "nope")
