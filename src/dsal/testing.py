"""Helpers for offline tests that script a model's replies."""

from __future__ import annotations

from itertools import count
from typing import Any

from dsal.llm import Reply, ToolCall

_call_ids = count(1)


def call(name: str, **args: Any) -> Reply:
    """A scripted reply containing one tool call."""
    return Reply(tool_calls=[ToolCall(id=f"c-{name}-{next(_call_ids)}", name=name, arguments=args)])
