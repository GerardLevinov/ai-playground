from pydantic import BaseModel

from ai_playground.judge import _squash
from ai_playground.llm.ollama_client import OllamaClient


class ItemCheck(BaseModel):
    quote: str
    present: bool


PROMPT = """Does the Answer say what the Item says?
First copy into quote, word for word, the sentence from the Answer that says it.
If there is no such sentence, write NONE.
Then set present to true or false. A sentence that says the opposite does not count.

Item: {item}

Answer:
{answer}
"""


def check_item(client: OllamaClient, item: str, answer: str) -> bool:
    check = client.generate_structured(PROMPT.format(item=item, answer=answer), ItemCheck)
    quote = _squash(check.quote)
    return check.present and quote != "" and quote in _squash(answer)