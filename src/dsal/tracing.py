"""Append-only event log. Every model call and tool call becomes one JSON line.

The log is the trace store: failure analysis, cost accounting, and the grounding judge all read it.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

Emit = Callable[..., None]


def null_emit(event: str, **data: Any) -> None:
    return None


class EventLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def bind(self, **context: Any) -> Emit:
        def emit(event: str, **data: Any) -> None:
            record = {"ts": round(time.time(), 3), "event": event, **context, **data}
            line = json.dumps(record, default=str)
            with self._lock, self.path.open("a") as f:
                f.write(line + "\n")

        return emit


def read_events(path: Path, **match: Any) -> list[dict[str, Any]]:
    if not Path(path).exists():
        return []
    out = []
    with Path(path).open() as f:
        for line in f:
            e = json.loads(line)
            if all(e.get(k) == v for k, v in match.items()):
                out.append(e)
    return out
