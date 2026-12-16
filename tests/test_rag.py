from ai_playground.index import Index
from ai_playground.rag import NOT_FOUND, answer_question
from ai_playground.structured_chunking import StructuredChunk


class FakeClient:
    def __init__(self, query_vector: list[float], reply: str = "answer") -> None:
        self.query_vector = query_vector
        self.reply = reply
        self.calls: list[list[dict]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.query_vector for _ in texts]

    def chat(self, messages, tools=None, model=None) -> dict:
        self.calls.append(messages)
        return {"role": "assistant", "content": self.reply}


def make_index() -> Index:
    chunks = [
        StructuredChunk(source="disk.md", index=0, doc_title="Disk", section="Mitigation", text="Delete old logs."),
        StructuredChunk(source="cpu.md", index=0, doc_title="CPU", section="Symptoms", text="Slow queries."),
    ]
    return Index(chunks, [[1.0, 0.0], [0.0, 1.0]])


def test_returns_model_answer_with_relevant_hits_only():
    client = FakeClient([1.0, 0.0], reply="  Delete old logs [disk.md - Mitigation]\n")
    result = answer_question(make_index(), "disk full", client)
    assert result.text == "Delete old logs [disk.md - Mitigation]"
    assert [hit.chunk.source for hit in result.hits] == ["disk.md"]
    assert result.found


def test_prompt_contains_source_header_and_question():
    client = FakeClient([1.0, 0.0])
    answer_question(make_index(), "disk full", client)
    user_prompt = client.calls[0][1]["content"]
    assert "[disk.md - Mitigation]" in user_prompt
    assert "Question: disk full" in user_prompt
    assert "Slow queries." not in user_prompt


def test_no_hits_skips_the_model():
    client = FakeClient([-1.0, 0.0])
    result = answer_question(make_index(), "chocolate cake", client)
    assert result.text == NOT_FOUND
    assert not result.found
    assert client.calls == []


def test_model_can_say_not_found():
    client = FakeClient([1.0, 0.0], reply=NOT_FOUND)
    result = answer_question(make_index(), "disk vendor phone", client)
    assert not result.found

    

def test_no_hits_returns_low_confidence_candidates():
    client = FakeClient([1.0, 2.0])  # closer to cpu.md than to disk.md
    result = answer_question(make_index(), "something vague", client, min_score=0.95)
    data = result.to_dict()
    assert data["match"] is False
    assert data["reason"] == "below_threshold"
    assert [item["source"] for item in data["low_confidence"]] == ["cpu.md", "disk.md"]
    assert client.calls == []


def test_found_answer_to_dict_lists_sources():
    client = FakeClient([1.0, 0.0], reply="Delete old logs.")
    data = answer_question(make_index(), "disk full", client).to_dict()
    assert data["match"] is True
    assert data["sources"] == [{"source": "disk.md", "section": "Mitigation", "score": 1.0}]

    

def test_model_declined_reason():
    client = FakeClient([1.0, 0.0], reply=NOT_FOUND)
    data = answer_question(make_index(), "disk vendor phone", client).to_dict()
    assert data["reason"] == "model_declined"
    assert [item["source"] for item in data["low_confidence"]] == ["disk.md"]