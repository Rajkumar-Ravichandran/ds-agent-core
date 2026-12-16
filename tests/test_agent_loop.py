import pytest

from dsal.agent_loop import Tool, run_tool_agent
from dsal.llm import FakeModel, Reply
from dsal.testing import call


def _tools():
    def add(a: int, b: int) -> str:
        return str(a + b)

    adder = Tool(
        "add",
        "Add two integers.",
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
        add,
    )
    finish = Tool(
        "submit",
        "Submit the answer.",
        {"type": "object", "properties": {"value": {"type": "integer"}}},
        lambda **_: "",
    )
    return adder, finish


def test_loop_runs_tools_recovers_from_errors_and_finishes():
    adder, finish = _tools()
    model = FakeModel(
        [
            call("add", a=1),
            Reply(content="thinking out loud"),
            call("add", a=1, b=2),
            call("submit", value=3),
        ]
    )
    events = []
    ep = run_tool_agent(model, "sys", "1+2?", [adder], finish, emit=lambda e, **d: events.append(e))
    assert ep.final == {"value": 3}
    assert ep.steps[0].error and "TypeError" in ep.steps[0].output
    assert ep.steps[1].output == "3"
    assert ep.repairs == ["nudge_tool_use"]
    assert events.count("tool_call") == 2 and events[-1] == "final"


def test_loop_rejects_malformed_final_arguments_and_recovers():
    adder, finish = _tools()
    model = FakeModel(
        [
            call("submit", _raw='{"value":'),
            call("submit", value=3),
        ]
    )

    episode = run_tool_agent(model, "sys", "answer", [adder], finish)

    assert episode.final == {"value": 3}
    assert episode.steps[0].error
    assert "Arguments were not valid JSON" in episode.steps[0].output
    assert episode.steps[1].tool == "submit"


def test_scripted_tool_calls_have_unique_ids():
    replies = [call("add", a=1, b=2), call("add", a=3, b=4)]

    assert len({reply.tool_calls[0].id for reply in replies}) == 2


def test_loop_stops_at_max_steps():
    adder, finish = _tools()
    ep = run_tool_agent(
        FakeModel([call("add", a=1, b=1)] * 3), "s", "u", [adder], finish, max_steps=3
    )
    assert ep.final is None and ep.stopped_reason == "max_steps"


@pytest.mark.parametrize("max_steps", [0, -1])
def test_loop_rejects_non_positive_step_limit(max_steps):
    adder, finish = _tools()

    with pytest.raises(ValueError, match="max_steps must be at least 1"):
        run_tool_agent(FakeModel([]), "s", "u", [adder], finish, max_steps=max_steps)


def test_loop_rejects_duplicate_tool_names_before_calling_model():
    adder, finish = _tools()
    duplicate = Tool("add", "Different action.", {"type": "object"}, lambda: "wrong")

    with pytest.raises(ValueError, match="duplicate tool name: add"):
        run_tool_agent(FakeModel([]), "sys", "user", [adder, duplicate], finish)


def test_loop_rejects_finish_tool_name_collision():
    adder, _ = _tools()
    finish = Tool("add", "Submit the answer.", {"type": "object"}, lambda **_: "")

    with pytest.raises(ValueError, match="duplicate tool name: add"):
        run_tool_agent(FakeModel([]), "sys", "user", [adder], finish)


def test_loop_rejects_blank_tool_names():
    blank = Tool("  ", "No name.", {"type": "object"}, lambda: "")
    _, finish = _tools()

    with pytest.raises(ValueError, match="tool names must be non-empty strings"):
        run_tool_agent(FakeModel([]), "sys", "user", [blank], finish)
