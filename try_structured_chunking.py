from pathlib import Path

from ai_playground.documents import load_documents
from ai_playground.structured_chunking import chunk_documents_by_headings

documents = load_documents(Path("runbooks"))
chunks = chunk_documents_by_headings(documents)

print(f"{len(documents)} documents -> {len(chunks)} chunks\n")

for chunk in chunks:
    print(f"--- {chunk.source} | #{chunk.index} | {chunk.section} | {len(chunk.text)} chars ---")
    print(chunk.embed_text)
    print()