# ds-agent-core

The small shared library behind three agentic data science projects:

| Project | What it is |
|---|---|
| [ds-analytics-agent](../ds-analytics-agent) | Text-to-SQL analytics agent, eval harness, BIRD audit, grounding judge, injection hardening |
| [ds-decision-agents](../ds-decision-agents) | Experimentation, metric-investigation, and causal-inference agents with known-truth simulators |
| [statarena](../statarena) | Benchmark and RL environment for statistical decision-making by agents, plus training |

## What's here

| Module | Purpose |
|---|---|
| `dsal.llm` | Provider-agnostic chat wrapper (LiteLLM) with seeds and retries; `FakeModel` for offline tests |
| `dsal.agent_loop` | Generic tool-calling loop: tools, a finishing tool, error recovery, full transcripts |
| `dsal.repair` | Tool-call repair middleware: calls written as text, misspelled tools, invalid JSON |
| `dsal.tracing` | Append-only event log, one JSON line per model call or tool call |
| `dsal.stats` | Wilson and item-bootstrap intervals, paired differences, exact McNemar, judge-error correction |
| `dsal.paths` | Where generated data and runs live (`DSAL_HOME`, default `~/.cache/ds-agent-lab`) |
| `dsal.testing` | Scripted tool-call replies for tests |

All projects share the `dsal` namespace package, so `from dsal.agent_loop import run_tool_agent`
works the same in each.

## Setup

```bash
uv sync && uv run pytest -q
```

The other projects depend on this one through a path dependency, so keep the folders side by side
(for example all under `~/Projects/`).
