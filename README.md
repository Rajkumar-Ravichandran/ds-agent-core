# ds-agent-core

The small shared library behind three agentic data science projects:

| Project | What it is |
|---|---|
| [ds-analytics-agent](../ds-analytics-agent) | Text-to-SQL analytics agent, eval harness, BIRD audit, grounding judge, injection hardening |
| [ds-decision-agents](../ds-decision-agents) | Experimentation, metric-investigation, and causal-inference agents with known-truth simulators |
| [statarena](../statarena) | Benchmark and RL environment for statistical decision-making by agents, plus training |

## Results at a glance

Local models only (Qwen3.5 9B and 2B via Ollama on an Apple M4 Max); every number reproduces from
a script in the projects, and every interval bootstraps over tasks.

| Finding | Evidence |
|---|---|
| Context beats prompt tricks | A semantic layer is worth +30 points on a business text-to-SQL set (78.9% vs. 48.9%); few-shot, voting, repair and schema placement each move it by under 5 points, which the data can't separate from zero |
| Measure the measuring stick first | Reading failure traces found a scorer bug worth 5.6 points, and later two security-measurement bugs, before any tuning |
| On BIRD, wandering is the bottleneck | 55% of runs ran out of steps on the 2026 Mini-Dev; doubling the budget barely helped (+1.7 points), so the fix is value lookup and answer-shape checks, not more turns |
| Tools that compute every number make agents safe | 0 false ship decisions across 45 trap-laden A/B tests; valid causal strategy in 40/40 standard cases |
| Rules and LLMs fail on opposite cases | Metric investigation: rules 57.5%, LLM 50%; a deterministic multi-cause fix takes rules to 72.5% on 200 unseen scenarios; a rules-plus-LLM hybrid reaches 100% in-sample (out-of-sample check pending) |
| Judges validated against humans | Against 88 human labels, held-out: rule judge 100% / 97.3% (TPR / TNR), LLM judge 94.1% / 100% |
| A benchmark with headroom | StatArena's hard causal tier: 5-10% for rule baselines, 100% reachable with the intended approach |

Pending (paused on the development laptop, see
[statarena/RUNBOOK.md](../statarena/RUNBOOK.md)): StatArena clean vs. injected results, the hard
causal tier with the 9B, the hybrid's out-of-sample check, the full BIRD Mini-Dev run, and training
a 2B model on StatArena decisions.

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

Supports Python 3.11–3.15. Install and test with `uv`.

```bash
uv sync && uv run pytest -q
```

The other projects depend on this one through a path dependency, so keep the folders side by side
(for example all under `~/Projects/`).
