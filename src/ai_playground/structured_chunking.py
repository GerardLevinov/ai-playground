from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ai_playground.documents import Document


@dataclass(frozen=True)
class StructuredChunk:
    source: str
    index: int
    doc_title: str
    section: str
    text: str

    @property
    def embed_text(self) -> str:
        """The text that gets embedded: title and section give the chunk its context."""
        header = f"{self.doc_title} - {self.section}" if self.section else self.doc_title
        return f"{header}\n{self.text}"


def chunk_by_headings(document: Document) -> list[StructuredChunk]:
    """Split one Markdown document into one chunk per '## ' section."""
    title = Path(document.source).stem  # fallback when there is no '# ' heading
    title_found = False
    in_code_block = False

    current_heading = ""
    current_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []

    for line in document.text.splitlines():
        if line.startswith("```"):
            in_code_block = not in_code_block

        if not in_code_block:
            if line.startswith("# ") and not title_found:
                title = line[2:].strip()
                title_found = True
                continue
            if line.startswith("## "):
                sections.append((current_heading, current_lines))
                current_heading = line[3:].strip()
                current_lines = []
                continue

        current_lines.append(line)

    sections.append((current_heading, current_lines))

    chunks: list[StructuredChunk] = []
    for heading, lines in sections:
        text = "\n".join(lines).strip()
        if not text:
            continue
        chunks.append(
            StructuredChunk(
                source=document.source,
                index=len(chunks),
                doc_title=title,
                section=heading,
                text=text,
            )
        )
    return chunks


def chunk_documents_by_headings(documents: list[Document]) -> list[StructuredChunk]:
    """Apply chunk_by_headings to every document and join the results."""
    chunks: list[StructuredChunk] = []
    for document in documents:
        chunks.extend(chunk_by_headings(document))
    return chunks