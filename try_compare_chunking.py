from pathlib import Path

from ai_playground.chunking import chunk_documents
from ai_playground.documents import load_documents
from ai_playground.llm.ollama_client import OllamaClient
from ai_playground.search import search
from ai_playground.structured_chunking import chunk_documents_by_headings

# (question, runbook that holds the answer, phrase that must appear in the right chunk)
CASES = [
    ("What should I do when the database has too many connections?", "postgres-connections.md", "pg_terminate"),
    ("Why is my disk full?", "disk-space.md", "df -h"),
    ("When should I page the on-call for high CPU?", "high-cpu-database.md", "affects customers"),
    ("Can I just raise max_connections?", "postgres-connections.md", "Do not raise"),
    ("Errors started right after a release, what now?", "failed-deployment.md", "Roll back"),
    ("Is it safe to add an index when the database CPU is high?", "high-cpu-database.md", "approval"),
]

documents = load_documents(Path("runbooks"))
fixed_chunks = chunk_documents(documents, size=300, overlap=50)
structured_chunks = chunk_documents_by_headings(documents)

client = OllamaClient()


def make_method(name, chunks, embed_texts):
    """Embed the chunks and return everything needed to search and to check results."""
    vectors = client.embed(["search_document: " + text for text in embed_texts])
    labels = [f"{chunk.source} #{chunk.index}" for chunk in chunks]
    lookup = {label: (chunk.source, chunk.text) for label, chunk in zip(labels, chunks)}
    return name, vectors, labels, lookup


methods = [
    make_method("fixed", fixed_chunks, [c.text for c in fixed_chunks]),
    make_method("structure+title", structured_chunks, [c.embed_text for c in structured_chunks]),
    make_method("structure, no title", structured_chunks, [c.text for c in structured_chunks]),
]

scores = {method[0]: [0, 0] for method in methods}  # name -> [top1 hits, top3 hits]

for question, source, phrase in CASES:
    print(f"\nQ: {question}")
    query_vector = client.embed(["search_query: " + question])[0]
    for name, vectors, labels, lookup in methods:
        results = search(query_vector, vectors, labels, top_k=3)

        rank = None
        for position, result in enumerate(results, start=1):
            chunk_source, chunk_text = lookup[result.text]
            if chunk_source == source and phrase in chunk_text:
                rank = position
                break

        if rank == 1:
            scores[name][0] += 1
        if rank is not None:
            scores[name][1] += 1

        top_label = results[0].text
        preview = lookup[top_label][1][:40].replace(chr(10), " ")
        print(f"  {name:<20} correct rank: {rank if rank else '-'}   top1: {top_label} ({preview})")

print(f"\nSummary ({len(CASES)} questions):")
for name, (top1, top3) in scores.items():
    print(f"  {name:<20} top1 {top1}/{len(CASES)}   top3 {top3}/{len(CASES)}")