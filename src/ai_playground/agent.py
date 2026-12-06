import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from pydantic import ValidationError


class ToolLoopError(Exception):
    """Raised when the model does not give a final answer in time."""


class ChatClient(Protocol):
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
    ) -> dict: ...


ToolFunction = Callable[[dict], object]


@dataclass(frozen=True)
class AgentResult:
    answer: str
    messages: list[dict]


def run_tool_loop(
    client: ChatClient,
    messages: list[dict],
    tools: list[dict],
    tool_functions: Mapping[str, ToolFunction],
    *,
    max_rounds: int = 5,
) -> AgentResult:
    history = list(messages)
    for _ in range(max_rounds):
        reply = client.chat(history, tools=tools)
        history.append(reply)

        tool_calls = reply.get("tool_calls")
        if not tool_calls:
            return AgentResult(answer=reply["content"], messages=history)

        for call in tool_calls:
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            result = _run_one_tool(name, arguments, tool_functions)
            history.append(
                {"role": "tool", "tool_name": name, "content": json.dumps(result)}
            )

    raise ToolLoopError(f"Model did not give a final answer within {max_rounds} rounds")


def _run_one_tool(
    name: str, arguments: dict, tool_functions: Mapping[str, ToolFunction]
) -> object:
    function = tool_functions.get(name)
    if function is None:
        return {"error": f"unknown tool: {name}"}
    try:
        return function(arguments)
    except ValidationError as e:
        return {"error": f"invalid arguments: {e}"}