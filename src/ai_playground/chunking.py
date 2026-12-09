from dataclasses import dataclass

from ai_playground.documents import Document


@dataclass(frozen=True)
class Chunk:
    source: str
    index: int
    text: str


def chunk_text(text: str, *, size: int = 300, overlap: int = 50) -> list[str]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be between 0 and size - 1")

    pieces = []
    start = 0
    while start < len(text):
        pieces.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return pieces


def chunk_documents(
    documents: list[Document], *, size: int = 300, overlap: int = 50
) -> list[Chunk]:
    chunks = []
    for document in documents:
        pieces = chunk_text(document.text, size=size, overlap=overlap)
        for index, piece in enumerate(pieces):
            chunks.append(Chunk(document.source, index, piece))
    return chunks