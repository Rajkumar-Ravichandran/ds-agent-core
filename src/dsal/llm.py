"""Provider-agnostic chat interface with a scripted fake for offline tests."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Reply:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)

    def as_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                }
                for tc in self.tool_calls
            ]
        return msg


class ChatModel(Protocol):
    name: str

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], seed: int | None = None
    ) -> Reply: ...


def default_model() -> str:
    return os.environ.get("DSAL_MODEL", "ollama_chat/qwen3.5:9b")


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    try:
        args = json.loads(raw or "{}")
        return args if isinstance(args, dict) else {"_raw": raw}
    except json.JSONDecodeError:
        return {"_raw": raw}


class LiteLLMModel:
    def __init__(
        self,
        model: str | None = None,
        temperature: float = 0.0,
        timeout_s: float = 300.0,
        retries: int = 2,
        max_tokens: int | None = 4096,
    ):
        self.name = model or default_model()
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("model name must be non-empty")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("temperature must be finite and non-negative")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError("retries must be a non-negative integer")
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0
        ):
            raise ValueError("max_tokens must be a non-negative integer or None")
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.retries = retries
        # Reasoning models occasionally generate until the timeout; a cap turns that into a short,
        # recoverable reply instead of a crashed episode.
        self.max_tokens = max_tokens

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], seed: int | None = None
    ) -> Reply:
        import litellm

        kwargs: dict[str, Any] = {
            "model": self.name,
            "messages": messages,
            "tools": tools or None,
            "temperature": self.temperature,
            "timeout": self.timeout_s,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens
        transient = (
            litellm.exceptions.APIConnectionError,
            litellm.exceptions.Timeout,
            litellm.exceptions.RateLimitError,
            litellm.exceptions.ServiceUnavailableError,
        )
        for attempt in range(self.retries + 1):
            try:
                resp = litellm.completion(**kwargs)
                break
            except transient:
                if attempt == self.retries:
                    raise
                time.sleep(2**attempt)
        msg = resp.choices[0].message
        calls = [
            ToolCall(
                id=tc.id or f"call_{i}",
                name=tc.function.name,
                arguments=_parse_arguments(tc.function.arguments),
            )
            for i, tc in enumerate(msg.tool_calls or [])
        ]
        usage = getattr(resp, "usage", None)
        return Reply(
            content=msg.content,
            tool_calls=calls,
            usage={
                "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            },
        )


class FakeModel:
    """Returns scripted replies in order; records the messages it was shown."""

    name = "fake"

    def __init__(self, replies: list[Reply]):
        self.replies = list(replies)
        self.seen: list[list[dict[str, Any]]] = []

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], seed: int | None = None
    ) -> Reply:
        self.seen.append([dict(m) for m in messages])
        if not self.replies:
            raise RuntimeError("FakeModel ran out of scripted replies")
        return self.replies.pop(0)
