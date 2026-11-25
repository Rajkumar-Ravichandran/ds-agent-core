from dsal.llm import Reply, ToolCall
from dsal.repair import repair_reply, sql_from_text

TOOLS = ["run_sql", "final_answer"]


def test_tool_call_written_as_text_is_recovered():
    text = '<tool_call>{"name": "run_sql", "arguments": {"sql": "SELECT 1"}}</tool_call>'
    reply, repairs = repair_reply(Reply(content=text), TOOLS)
    assert reply.tool_calls[0].arguments == {"sql": "SELECT 1"}
    assert [r.kind for r in repairs] == ["tool_call_in_text"]


def test_misspelled_tool_and_invalid_json_are_fixed():
    raw = ToolCall("1", "final_anwser", {"_raw": '{"answer": "x", "sql": "SELECT 1",}'})
    reply, repairs = repair_reply(Reply(tool_calls=[raw]), TOOLS)
    assert reply.tool_calls[0].name == "final_answer"
    assert reply.tool_calls[0].arguments == {"answer": "x", "sql": "SELECT 1"}
    assert {r.kind for r in repairs} == {"tool_name", "arguments_json"}


def test_sql_from_text_takes_last_block():
    assert sql_from_text("```sql\nSELECT 1\n```\nthen\n```sql\nSELECT 2\n```") == "SELECT 2"
