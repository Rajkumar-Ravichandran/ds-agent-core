"""Tool-call repair middleware.

Small models often emit a tool call as text, misspell a tool name, or produce invalid JSON. Repairing
these keeps one malformed call from ending an attempt. Every repair is recorded so its effect can be
measured.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass

from dsal.llm import Reply, ToolCall

_TOOL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_SQL_BLOCK = re.compile(r"```sql\s*(.*?)```", re.S | re.I)


@dataclass
class Repair:
    kind: str
    detail: str


def _loads_lenient(text: str) -> dict | None:
    for candidate in (text, re.sub(r",\s*([}\]])", r"\1", text)):
        try:
            value = json.loads(candidate)
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            continue
    return None


def _calls_from_text(content: str) -> list[ToolCall]:
    calls = []
    for i, blob in enumerate(_TOOL_TAG.findall(content) or _JSON_BLOCK.findall(content)):
        obj = _loads_lenient(blob)
        if obj and "name" in obj:
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = _loads_lenient(args) or {"_raw": args}
            calls.append(ToolCall(id=f"repaired_{i}", name=str(obj["name"]), arguments=args))
    return calls


def repair_reply(reply: Reply, tool_names: list[str]) -> tuple[Reply, list[Repair]]:
    repairs: list[Repair] = []
    calls = list(reply.tool_calls)

    if not calls and reply.content:
        calls = _calls_from_text(reply.content)
        if calls:
            repairs.append(Repair("tool_call_in_text", ", ".join(c.name for c in calls)))

    fixed = []
    for call in calls:
        if call.name not in tool_names:
            match = difflib.get_close_matches(call.name, tool_names, n=1, cutoff=0.75)
            if match:
                repairs.append(Repair("tool_name", f"{call.name} -> {match[0]}"))
                call = ToolCall(call.id, match[0], call.arguments)
        if "_raw" in call.arguments and isinstance(call.arguments["_raw"], str):
            obj = _loads_lenient(call.arguments["_raw"])
            if obj is not None:
                repairs.append(Repair("arguments_json", call.name))
                call = ToolCall(call.id, call.name, obj)
        fixed.append(call)

    return Reply(content=reply.content, tool_calls=fixed, usage=reply.usage), repairs


def sql_from_text(content: str | None) -> str | None:
    """Last SQL code block in free text, used when a model answers without calling final_answer."""
    if not content:
        return None
    blocks = _SQL_BLOCK.findall(content)
    return blocks[-1].strip() if blocks else None
