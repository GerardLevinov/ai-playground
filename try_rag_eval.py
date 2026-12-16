from pathlib import Path

from ai_playground.documents import load_documents
from ai_playground.evaluation import find_rank, hit_rate, mean_reciprocal_rank
from ai_playground.index import load_or_build, retrieve
from ai_playground.llm.ollama_client import OllamaClient
from ai_playground.rag import MIN_SCORE

DISK, CPU = "disk-space.md", "high-cpu-database.md"
DEPLOY, PG = "failed-deployment.md", "postgres-connections.md"

# (question number, question, expected file, expected section)
EXPECTED = [
    (1, "There are errors after a new release, what can I do?", DEPLOY, "Mitigation"),
    (2, "I got an alert that database X is at 90% cpu usage, how long should I wait before paging someone?", CPU, "Escalation"),
    (3, 'New clients can\'t connect to the database and I see "too many clients" errors, what is going on?', PG, "Symptoms"),
    (4, "The disk is almost full, how do I find out what is eating the space?", DISK, "Diagnosis"),
    (5, "The database CPU is pegged, how do I find which query is causing it?", CPU, "Diagnosis"),
    (6, "One query is burning all the CPU right now, what can I do about it?", CPU, "Mitigation"),
    (7, "We're out of DB connections, how do I free some up quickly?", PG, "Mitigation"),
    (8, "I cleaned what I could and the disk is still filling up, who do I call?", DISK, "Escalation"),
    (9, "The release went red, where do I look first?", DEPLOY, "Diagnosis"),
    (10, "What kind of errors would tell me a server ran out of storage?", DISK, "Symptoms"),
    (14, "A deployment failed, how do I roll it back and who has to approve the rollback?", DEPLOY, "Mitigation"),
    (15, "Postgres is out of connections, how do I free them and what should max_connections be set to?", PG, "Mitigation"),
]

UNANSWERABLE = [
    (11, "Who can access the database?"),
    (12, "How can I run SQL query on a certain database?"),
    (13, 'How can I search for an on-call for "Payments" team?'),
]

client = OllamaClient()
index = load_or_build(load_documents(Path("runbooks")), Path("index.json"), client)

ranks = []
for number, question, source, section in EXPECTED:
    hits = retrieve(index, question, client, top_k=4, min_score=MIN_SCORE)
    rank = find_rank(hits, source, section)
    ranks.append(rank)
    print(f"Q{number}: rank={rank}  ({source} - {section})")

print()
for k in (3, 4):
    print(f"k={k}: hit rate={hit_rate(ranks, k):.2f}  MRR={mean_reciprocal_rank(ranks, k):.2f}")

print("\nUnanswerable (best: nothing retrieved)")
for number, question in UNANSWERABLE:
    hits = retrieve(index, question, client, top_k=1, min_score=MIN_SCORE)
    result = f"{hits[0].score:.3f} {hits[0].chunk.source} - {hits[0].chunk.section}" if hits else "nothing"
    print(f"Q{number}: {result}")


    

# --- Threshold calibration ---
answerable = [
    (retrieve(index, question, client, top_k=4, min_score=0.0), source, section)
    for _, question, source, section in EXPECTED
]
unanswerable = [
    retrieve(index, question, client, top_k=1, min_score=0.0)
    for _, question in UNANSWERABLE
]

print("\nThreshold calibration")
for threshold in [0.55, 0.58, 0.60, 0.62, 0.64, 0.66]:
    ranks = [
        find_rank([h for h in hits if h.score >= threshold], source, section)
        for hits, source, section in answerable
    ]
    blocked = sum(1 for hits in unanswerable if hits[0].score < threshold)
    print(
        f"{threshold:.2f}  hit@3={hit_rate(ranks, 3):.2f}  "
        f"hit@4={hit_rate(ranks, 4):.2f}  blocked={blocked}/{len(unanswerable)}"
    )