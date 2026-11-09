from ai_playground.llm.ollama_client import OllamaClient

client = OllamaClient()
print(client.generate("Explain what an AI agent is in 3 sentences."))