from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol

from ai_playground.documents import Document
from ai_playground.search import search
from ai_playground.structured_chunking import StructuredChunk, chunk_documents_by_headings


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class Index:
    chunks: list[StructuredChunk]
    vectors: list[list[float]]  # vectors[i] belongs to chunks[i]
    fingerprint: str = ""  # hash of the documents the index was built from


@dataclass(frozen=True)
class Hit:
    score: float
    chunk: StructuredChunk


def build_index(chunks: list[StructuredChunk], embedder: Embedder) -> Index:
    if not chunks:
        raise ValueError("cannot build an index from zero chunks")
    vectors = embedder.embed([chunk.embed_text for chunk in chunks])
    return Index(chunks, vectors)


def save_index(index: Index, path: Path) -> None:
    data = {
        "fingerprint": index.fingerprint,
        "chunks": [asdict(chunk) for chunk in index.chunks],
        "vectors": index.vectors,
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def load_index(path: Path) -> Index:
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks = [StructuredChunk(**item) for item in data["chunks"]]
    return Index(chunks, data["vectors"], data.get("fingerprint", ""))


def fingerprint_documents(documents: list[Document]) -> str:
    digest = hashlib.sha256()
    for document in documents:
        digest.update(json.dumps([document.source, document.text]).encode("utf-8"))
    return digest.hexdigest()


def load_or_build(documents: list[Document], path: Path, embedder: Embedder) -> Index:
    """Reuse the saved index if the documents did not change, otherwise rebuild it."""
    current = fingerprint_documents(documents)
    if path.exists():
        saved = load_index(path)
        if saved.fingerprint == current:
            return saved
    print(f"Building index: {path}")
    index = replace(build_index(chunk_documents_by_headings(documents), embedder), fingerprint=current)
    save_index(index, path)
    return index


def retrieve(
    index: Index,
    query: str,
    embedder: Embedder,
    *,
    top_k: int = 3,
    min_score: float = 0.0,
) -> list[Hit]:
    query_vector = embedder.embed([query])[0]
    positions = [str(i) for i in range(len(index.chunks))]
    results = search(query_vector, index.vectors, positions, top_k=top_k, min_score=min_score)
    return [Hit(result.score, index.chunks[int(result.text)]) for result in results]