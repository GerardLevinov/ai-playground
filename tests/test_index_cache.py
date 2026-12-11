from ai_playground.documents import Document
from ai_playground.index import load_or_build


class CountingEmbedder:
    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return [[1.0, 0.0] for _ in texts]


def make_docs(step):
    return [Document("disk.md", f"# Disk Space\n## Mitigation\n{step}")]


def test_unchanged_documents_reuse_saved_index(tmp_path):
    embedder = CountingEmbedder()
    path = tmp_path / "index.json"
    load_or_build(make_docs("Delete old logs."), path, embedder)
    load_or_build(make_docs("Delete old logs."), path, embedder)
    assert embedder.calls == 1


def test_changed_document_rebuilds_index(tmp_path):
    embedder = CountingEmbedder()
    path = tmp_path / "index.json"
    load_or_build(make_docs("Delete old logs."), path, embedder)
    index = load_or_build(make_docs("Expand the volume."), path, embedder)
    assert embedder.calls == 2
    assert index.chunks[0].text == "Expand the volume."