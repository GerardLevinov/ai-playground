from ai_playground.coverage import check_item
from ai_playground.llm.ollama_client import OllamaClient

client = OllamaClient()
item = "Do not cancel the query without the on-call developer's approval"

answers = [
    "Ask the on-call developer before you cancel the query.",
    "Cancel the query immediately, no approval is needed.",
    "Check the top queries by total execution time.",
]

for answer in answers:
    print(check_item(client, item, answer), "-", answer)