"""Generic tool-calling loop shared by the Day 2 agents.

A Tool is a JSON schema plus a Python function returning text. One tool is marked as the finishing
tool; calling it ends the episode and its arguments become the agent's answer. Tool exceptions are
returned to the model as text so it can recover. Every step is emitted to the event log.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from dsal.llm import ChatModel
from dsal.repair import repair_reply
from dsal.tracing import Emit, null_emit


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., str]

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolStep:
    tool: str
    arguments: dict[str, Any]
    output: str
    error: bool = False


@dataclass
class Episode:
    final: dict[str, Any] | None
    steps: list[ToolStep] = field(default_factory=list)
    stopped_reason: str = "final"
    repairs: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list, repr=False)
    tools: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("messages")
        d.pop("tools")
        return d


def run_tool_agent(
    model: ChatModel,
    system: str,
    user: str,
    tools: list[Tool],
    finish: Tool,
    max_steps: int = 15,
    seed: int | None = None,
    emit: Emit = null_emit,
    repair: bool = True,
) -> Episode:
    by_name: dict[str, Tool] = {}
    for tool in [*tools, finish]:
        if not isinstance(tool.name, str) or not tool.name.strip():
            raise ValueError("tool names must be non-empty strings")
        if tool.name in by_name:
            raise ValueError(f"duplicate tool name: {tool.name}")
        by_name[tool.name] = tool
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    specs = [t.spec() for t in by_name.values()]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    ep = Episode(final=None, messages=messages, tools=specs)
    start = time.perf_counter()
    for step in range(max_steps):
        t0 = time.perf_counter()
        reply = model.chat(messages, specs, seed=seed)
        emit(
            "model_call",
            step=step,
            latency_s=round(time.perf_counter() - t0, 3),
            n_tool_calls=len(reply.tool_calls),
            content=(reply.content or "")[:2000],
            **reply.usage,
        )
        ep.prompt_tokens += reply.usage.get("prompt_tokens", 0)
        ep.completion_tokens += reply.usage.get("completion_tokens", 0)
        if repair:
            reply, repairs = repair_reply(reply, list(by_name))
            for r in repairs:
                ep.repairs.append(r.kind)
                emit("repair", step=step, kind=r.kind, detail=r.detail)
        messages.append(reply.as_message())
        if not reply.tool_calls:
            messages.append(
                {"role": "user", "content": f"Use the tools. Finish by calling {finish.name}."}
            )
            ep.repairs.append("nudge_tool_use")
            continue
        for call in reply.tool_calls:
            if call.name == finish.name and "_raw" not in call.arguments:
                ep.final = call.arguments
                ep.steps.append(ToolStep(call.name, call.arguments, ""))
                emit("final", step=step, arguments=call.arguments)
                ep.latency_s = round(time.perf_counter() - start, 3)
                return ep
            t1 = time.perf_counter()
            if call.name == finish.name:
                output = f"Arguments were not valid JSON: {call.arguments['_raw']!r}"
                error = True
            else:
                tool = by_name.get(call.name)
                if tool is None:
                    output, error = (
                        f"Unknown tool {call.name!r}. Available: {', '.join(by_name)}",
                        True,
                    )
                elif "_raw" in call.arguments:
                    output, error = (
                        f"Arguments were not valid JSON: {call.arguments['_raw']!r}",
                        True,
                    )
                else:
                    try:
                        output, error = tool.fn(**call.arguments), False
                    except Exception as e:  # returned to the model so it can recover
                        output, error = f"Error: {type(e).__name__}: {e}", True
            emit(
                "tool_call",
                step=step,
                tool=call.name,
                arguments=call.arguments,
                output=output[:4000],
                error=error,
                latency_s=round(time.perf_counter() - t1, 3),
            )
            ep.steps.append(ToolStep(call.name, call.arguments, output, error))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
    ep.stopped_reason = "max_steps"
    ep.latency_s = round(time.perf_counter() - start, 3)
    return ep
