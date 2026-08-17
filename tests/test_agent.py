"""ReAct loop tests, driven by the scripted MockProvider (zero network).

These lock in the loop's contract independent of any real model:
  - a tool call is dispatched and its result threaded back by tool_call_id,
  - the loop stops when the model answers with no tool calls,
  - malformed / unknown tool calls become recoverable observations,
  - the max_steps ceiling forces termination.
"""

from autoresearcher.agent import ReActAgent
from autoresearcher.llm.base import LLMResponse, ToolCall, ToolCallValidationError
from autoresearcher.llm.mock_provider import MockProvider
from autoresearcher.tools import default_tools


def _tool_call(name: str, args_json: str, call_id: str = "call_1") -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(id=call_id, name=name, arguments_raw=args_json)])


def test_single_tool_then_answer():
    # Turn 1: model asks for a calculation. Turn 2: model gives the answer.
    provider = MockProvider(
        [
            _tool_call("calculator", '{"expression": "6 * 7"}'),
            LLMResponse(content="The answer is 42."),
        ]
    )
    agent = ReActAgent(provider, default_tools(), verbose=False)
    result = agent.run("What is six times seven?")

    assert result.answer == "The answer is 42."
    assert result.stopped_reason == "final_answer"

    # The tool result must have been threaded back as a role:"tool" message
    # carrying the matching tool_call_id, right after the assistant's tool turn.
    second_call_messages = provider.calls[1]["messages"]
    tool_msgs = [m for m in second_call_messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "call_1"
    assert tool_msgs[0]["content"] == "42"


def test_unknown_tool_is_recoverable():
    # The model hallucinates a tool that doesn't exist, then recovers.
    provider = MockProvider(
        [
            _tool_call("teleporter", "{}"),
            LLMResponse(content="Recovered without that tool."),
        ]
    )
    agent = ReActAgent(provider, default_tools(), verbose=False)
    result = agent.run("do something")

    assert result.answer == "Recovered without that tool."
    # The observation fed back must be an ERROR (not a crash).
    tool_msg = [m for m in provider.calls[1]["messages"] if m.get("role") == "tool"][0]
    assert tool_msg["content"].startswith("ERROR: unknown tool")


def test_malformed_json_args_is_recoverable():
    provider = MockProvider(
        [
            _tool_call("calculator", "{not valid json"),
            LLMResponse(content="ok"),
        ]
    )
    agent = ReActAgent(provider, default_tools(), verbose=False)
    agent.run("q")
    tool_msg = [m for m in provider.calls[1]["messages"] if m.get("role") == "tool"][0]
    assert "not valid JSON" in tool_msg["content"]


def test_provider_side_invalid_tool_call_recovers():
    # Turn 1: the provider rejects the model's malformed tool call (400).
    # The loop must nudge the model, which then answers on turn 2.
    provider = MockProvider(
        [
            ToolCallValidationError("missing properties: 'query'"),
            LLMResponse(content="Recovered after fixing the call."),
        ]
    )
    agent = ReActAgent(provider, default_tools(), verbose=False)
    result = agent.run("q")

    assert result.answer == "Recovered after fixing the call."
    # A correction message was injected before the retry.
    retry_messages = provider.calls[1]["messages"]
    assert any(
        m["role"] == "user" and "was invalid" in m["content"] for m in retry_messages
    )


def test_max_steps_forces_termination():
    # Model that ALWAYS wants another tool call would loop forever without a cap.
    always_tool = [_tool_call("calculator", '{"expression": "1+1"}') for _ in range(50)]
    provider = MockProvider(always_tool)
    agent = ReActAgent(provider, default_tools(), max_steps=3, verbose=False)
    result = agent.run("loop forever")

    assert result.stopped_reason == "max_steps"
    # 3 tool-call steps recorded, plus the forced final answer step.
    tool_steps = [s for s in result.steps if s.kind == "tool_call"]
    assert len(tool_steps) == 3
