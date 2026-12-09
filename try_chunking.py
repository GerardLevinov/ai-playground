from pathlib import Path

from ai_playground.chunking import chunk_documents
from ai_playground.documents import load_documents

documents = load_documents(Path("runbooks"))
chunks = chunk_documents(documents, size=300, overlap=50)

print(f"{len(documents)} documents -> {len(chunks)} chunks")
for chunk in chunks:
    if chunk.source == "postgres-connections.md":
        print(f"\n----- {chunk.source} #{chunk.index} -----")
        print(chunk.text)