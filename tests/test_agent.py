import json

import pytest
from pydantic import BaseModel

from ai_playground.agent import ToolLoopError, run_tool_loop

MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "echo"}}]


class FakeChatClient:
    """Returns pre-written replies, one per call, and records what it was sent."""

    def __init__(self, replies: list[dict]) -> None:
        self._replies = list(replies)
        self.calls: list[dict] = []

    def chat(self, messages, tools=None, model=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        return self._replies.pop(0)


def answer_reply(text: str) -> dict:
    return {"role": "assistant", "content": text}


def tool_call_reply(name: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": name, "arguments": arguments}}],
    }


def test_returns_answer_when_model_does_not_call_tools():
    client = FakeChatClient([answer_reply("hello")])

    result = run_tool_loop(client, MESSAGES, TOOLS, {})

    assert result.answer == "hello"
    assert len(client.calls) == 1
    assert client.calls[0]["tools"] == TOOLS


def test_runs_tool_and_sends_result_back_to_model():
    seen = []

    def echo(arguments: dict):
        seen.append(arguments)
        return ["found it"]

    client = FakeChatClient([tool_call_reply("echo", {"query": "x"}), answer_reply("done")])

    result = run_tool_loop(client, MESSAGES, TOOLS, {"echo": echo})

    assert seen == [{"query": "x"}]
    assert result.answer == "done"
    second_call = client.calls[1]["messages"]
    assert second_call[-1] == {
        "role": "tool",
        "tool_name": "echo",
        "content": json.dumps(["found it"]),
    }
    # the model's own request must be in the history it receives back
    assert second_call[-2]["tool_calls"][0]["function"]["name"] == "echo"


def test_result_contains_full_history():
    client = FakeChatClient([tool_call_reply("echo", {}), answer_reply("done")])

    result = run_tool_loop(client, MESSAGES, TOOLS, {"echo": lambda arguments: []})

    assert [m["role"] for m in result.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]


def test_does_not_modify_callers_messages():
    original = [{"role": "user", "content": "hi"}]
    client = FakeChatClient([tool_call_reply("echo", {}), answer_reply("done")])

    run_tool_loop(client, original, TOOLS, {"echo": lambda arguments: []})

    assert original == [{"role": "user", "content": "hi"}]


def test_runs_multiple_tool_calls_from_one_reply_in_order():
    order = []
    reply = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"function": {"name": "first", "arguments": {}}},
            {"function": {"name": "second", "arguments": {}}},
        ],
    }
    client = FakeChatClient([reply, answer_reply("done")])
    tool_functions = {
        "first": lambda arguments: order.append("first"),
        "second": lambda arguments: order.append("second"),
    }

    run_tool_loop(client, MESSAGES, TOOLS, tool_functions)

    assert order == ["first", "second"]
    tool_messages = [m for m in client.calls[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_name"] for m in tool_messages] == ["first", "second"]


def test_unknown_tool_is_reported_to_model_not_raised():
    client = FakeChatClient([tool_call_reply("nope", {}), answer_reply("done")])

    result = run_tool_loop(client, MESSAGES, TOOLS, {})

    assert result.answer == "done"
    tool_message = client.calls[1]["messages"][-1]
    assert "unknown tool: nope" in json.loads(tool_message["content"])["error"]


def test_invalid_arguments_are_reported_to_model_not_raised():
    class Args(BaseModel):
        query: str

    def strict(arguments: dict):
        Args.model_validate(arguments)

    client = FakeChatClient([tool_call_reply("strict", {}), answer_reply("done")])

    result = run_tool_loop(client, MESSAGES, TOOLS, {"strict": strict})

    assert result.answer == "done"
    tool_message = client.calls[1]["messages"][-1]
    assert "invalid arguments" in json.loads(tool_message["content"])["error"]


def test_raises_when_model_never_stops_calling_tools():
    replies = [tool_call_reply("echo", {}) for _ in range(3)]
    client = FakeChatClient(replies)

    with pytest.raises(ToolLoopError, match="3 rounds"):
        run_tool_loop(client, MESSAGES, TOOLS, {"echo": lambda arguments: []}, max_rounds=3)