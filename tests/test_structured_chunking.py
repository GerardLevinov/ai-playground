from ai_playground.documents import Document
from ai_playground.structured_chunking import (
    chunk_by_headings,
    chunk_documents_by_headings,
)

RUNBOOK = """# Disk Space

## Symptoms
Disk usage above 90%.

## Mitigation
Delete old logs.
"""


def test_one_chunk_per_section_with_metadata():
    chunks = chunk_by_headings(Document(source="disk-space.md", text=RUNBOOK))

    assert [c.section for c in chunks] == ["Symptoms", "Mitigation"]
    assert all(c.doc_title == "Disk Space" for c in chunks)
    assert all(c.source == "disk-space.md" for c in chunks)
    assert chunks[0].text == "Disk usage above 90%."


def test_embed_text_contains_title_and_section():
    chunk = chunk_by_headings(Document(source="disk-space.md", text=RUNBOOK))[1]

    assert chunk.embed_text == "Disk Space - Mitigation\nDelete old logs."


def test_empty_section_is_skipped():
    text = "# Title\n\n## Empty\n\n## Full\nSome content.\n"
    chunks = chunk_by_headings(Document(source="a.md", text=text))

    assert [c.section for c in chunks] == ["Full"]
    assert chunks[0].index == 0


def test_document_without_headings_is_one_chunk():
    chunks = chunk_by_headings(Document(source="notes/plain.md", text="Just text.\nMore text."))

    assert len(chunks) == 1
    assert chunks[0].doc_title == "plain"
    assert chunks[0].section == ""
    assert chunks[0].text == "Just text.\nMore text."


def test_hash_inside_code_block_is_not_a_heading():
    text = "# Title\n\n## Fix\n```bash\n# restart it\nsystemctl restart app\n```\n"
    chunks = chunk_by_headings(Document(source="a.md", text=text))

    assert len(chunks) == 1
    assert "# restart it" in chunks[0].text


def test_chunk_documents_by_headings_joins_all_documents():
    docs = [
        Document(source="a.md", text="# A\n\n## One\nx\n"),
        Document(source="b.md", text="# B\n\n## One\ny\n\n## Two\nz\n"),
    ]
    chunks = chunk_documents_by_headings(docs)

    assert [(c.source, c.section) for c in chunks] == [
        ("a.md", "One"),
        ("b.md", "One"),
        ("b.md", "Two"),
    ]