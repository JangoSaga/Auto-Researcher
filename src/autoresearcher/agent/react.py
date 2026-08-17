"""The hand-rolled ReAct loop — the core primitive of the whole project.

reason -> act -> observe -> repeat, until the model stops calling tools or we
hit a hard step ceiling. No framework: every mechanism the loop needs is written
out explicitly here so the primitives are visible.

The five things this file demonstrates (the Phase 1 lesson, in code):
  1. Tool schemas are handed to the model each turn (`tools.specs()`).
  2. Tool CALLS are parsed from the model's structured reply (LLMResponse).
  3. Results are fed BACK as `role:"tool"` messages tagged with tool_call_id.
  4. STOPPING: the model answers with no tool calls, or we hit max_steps.
  5. ERRORS become observations, so a bad tool call is recoverable, not fatal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from autoresearcher.llm.base import (
    LLMProvider,
    LLMResponse,
    ToolCall,
    ToolCallValidationError,
)
from autoresearcher.tools.base import ToolRegistry

DEFAULT_SYSTEM_PROMPT = """You are AutoResearcher, a careful research assistant.
You answer questions by REASONING and USING TOOLS, never by guessing.

How to work:
- If a question needs current information, facts you are unsure of, or any math,
  CALL A TOOL. Do not fabricate facts or numbers.
- Work one step at a time. You may call tools several times, using each result
  to decide the next step.
- When a tool returns an ERROR, read it and try to recover (rephrase the query,
  fix the arguments, or use a different tool).
- Base your final answer only on tool results and well-established facts. When
  you used web_search, cite the SOURCE urls you relied on.
- As soon as you have enough to answer, STOP calling tools and write the final
  answer as clear prose.
"""


@dataclass
class Step:
    """One recorded loop iteration — the transparency trail behind an answer."""

    kind: str  # "tool_call" | "final" | "max_steps"
    detail: str


@dataclass
class AgentResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    stopped_reason: str = "final_answer"  # "final_answer" | "max_steps"


class ReActAgent:
    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 8,
        verbose: bool = True,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.verbose = verbose

    # -- public API ---------------------------------------------------------

    def run(self, question: str) -> AgentResult:
        """Drive the reason/act/observe loop until an answer or the step ceiling."""
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
        ]
        steps: list[Step] = []

        for step_no in range(1, self.max_steps + 1):
            # REASON: ask the model what to do next, giving it the tool menu.
            try:
                response = self.provider.chat(messages, tools=self.tools.specs())
            except ToolCallValidationError as exc:
                # The provider rejected the model's own malformed tool call
                # (e.g. missing a required argument). We never received a call
                # to dispatch, so we can't reply with role:"tool"; instead we
                # nudge the model with a plain correction and let it retry. This
                # consumes a step, so a persistently broken model still hits the
                # max_steps ceiling rather than looping forever.
                self._log(
                    f"[step {step_no}] provider rejected an invalid tool call; "
                    "asking model to retry."
                )
                steps.append(Step("tool_call", f"invalid tool call rejected by provider -> {exc}"))
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous tool call was invalid and was rejected "
                            f"by the tool runtime: {exc}\nReissue a corrected tool "
                            "call including every required argument, or answer directly."
                        ),
                    }
                )
                continue

            # STOP condition #1: no tool calls => the model is answering.
            if not response.has_tool_calls:
                answer = response.content or ""
                messages.append({"role": "assistant", "content": answer})
                steps.append(Step("final", answer))
                self._log(f"[step {step_no}] final answer produced.")
                return AgentResult(answer, steps, messages, "final_answer")

            # ACT: record the model's tool-call turn verbatim so ids line up.
            messages.append(self._assistant_turn(response))

            # OBSERVE: execute each requested tool, feed results back by id.
            for call in response.tool_calls:
                observation = self._dispatch(call)
                preview = observation.replace("\n", " ")[:140]
                self._log(f"[step {step_no}] {call.name}({call.arguments}) -> {preview}")
                steps.append(Step("tool_call", f"{call.name}({call.arguments}) -> {preview}"))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": observation,
                    }
                )
            # ...loop back to REASON with the new observations in context.

        # STOP condition #2: step ceiling hit. Force a final answer WITHOUT tools
        # so the loop is guaranteed to terminate.
        self._log(f"[max_steps={self.max_steps}] forcing a final answer.")
        messages.append(
            {
                "role": "user",
                "content": (
                    "You have reached the tool-use step limit. Give your best "
                    "final answer now using the information already gathered."
                ),
            }
        )
        final = self.provider.chat(messages)  # no tools => must answer in text
        answer = final.content or ""
        messages.append({"role": "assistant", "content": answer})
        steps.append(Step("max_steps", answer))
        return AgentResult(answer, steps, messages, "max_steps")

    # -- internals ----------------------------------------------------------

    def _assistant_turn(self, response: LLMResponse) -> dict:
        """Rebuild the assistant message (with its tool_calls) for the transcript.

        The follow-up `role:"tool"` messages reference these ids, so this turn
        MUST be in the history or the API rejects the next request as malformed.
        """
        return {
            "role": "assistant",
            "content": response.content,  # may be None when only calling tools
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        # Echo the raw JSON string back exactly as issued.
                        "arguments": call.arguments_raw or "{}",
                    },
                }
                for call in response.tool_calls
            ],
        }

    def _dispatch(self, call: ToolCall) -> str:
        """Run one tool call, converting every failure mode into an observation.

        None of these branches raise: a hallucinated tool name, malformed JSON
        args, wrong argument names, or a tool that throws all come back as text
        the model can read and recover from. That resilience is the difference
        between a demo and something that survives real, messy model output.
        """
        tool = self.tools.get(call.name)
        if tool is None:
            return (
                f"ERROR: unknown tool {call.name!r}. "
                f"Available tools: {self.tools.names()}."
            )
        if not call.arguments_valid:
            return (
                f"ERROR: arguments for {call.name} were not valid JSON: "
                f"{call.arguments_raw!r}. Re-issue the call with valid JSON."
            )
        try:
            return tool.run(call.arguments)
        except TypeError as exc:
            # Usually wrong/missing argument names vs. the tool's schema.
            return f"ERROR: bad arguments for {call.name}: {exc}"
        except Exception as exc:  # noqa: BLE001 - deliberately broad: never crash the loop
            return f"ERROR: tool {call.name} raised: {exc}"

    def _log(self, message: str) -> None:
        if self.verbose:
            print(f"  · {message}")
