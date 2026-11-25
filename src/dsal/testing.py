"""Helpers for offline tests that script a model's replies."""

from __future__ import annotations

from typing import Any

from dsal.llm import Reply, ToolCall


def call(name: str, **args: Any) -> Reply:
    """A scripted reply containing one tool call."""
    return Reply(tool_calls=[ToolCall(id=f"c-{name}", name=name, arguments=args)])
