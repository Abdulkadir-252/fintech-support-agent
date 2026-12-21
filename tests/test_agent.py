import json

from app.agent import ERROR_REPLY, FALLBACK_REPLY, SupportAgent
from app.tools import make_context
from tests.conftest import FakeClient, response, text, tool_use


def run(db, script, user_text="hi", customer_id=1, **agent_kwargs):
    client = FakeClient(script)
    agent = SupportAgent(client, **agent_kwargs)
    messages = [{"role": "user", "content": user_text}]
    result = agent.run(messages, make_context(db, customer_id))
    return result, messages, client


def test_plain_answer_without_tools(db):
    result, messages, client = run(db, [response("end_turn", text("Hello! How can I help?"))])
    assert result.reply == "Hello! How can I help?"
    assert result.tool_calls == []
    assert messages[-1]["role"] == "assistant"
    req = client.requests[0]
    assert req["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in req["betas"]
    assert {t["name"] for t in req["tools"]} >= {"search_help_center", "request_card_freeze"}


def test_tool_loop_runs_tools_and_sends_results_back(db):
    script = [
        response("tool_use", text("Let me check."), tool_use("t1", "get_account_balances", {})),
        response("end_turn", text("Your cash balance is 12,450.75 TRY.")),
    ]
    result, messages, client = run(db, script, "What is my balance?")
    assert result.reply.endswith("12,450.75 TRY.")
    assert [c.name for c in result.tool_calls] == ["get_account_balances"]
    # Second request must contain the tool_result for t1.
    second = client.requests[1]["messages"]
    tool_results = second[-1]["content"]
    assert tool_results[0]["tool_use_id"] == "t1"
    assert json.loads(tool_results[0]["content"])["accounts"][0]["balance"] == "12450.75"


def test_parallel_tool_calls_return_in_one_message(db):
    script = [
        response(
            "tool_use",
            tool_use("a", "get_card_status", {}),
            tool_use("b", "search_help_center", {"query": "lost card"}),
        ),
        response("end_turn", text("Done.")),
    ]
    _, messages, _ = run(db, script)
    results = messages[-2]["content"]  # last user message before the final assistant turn
    assert [r["tool_use_id"] for r in results] == ["a", "b"]


def test_tool_error_is_reported_to_the_model(db):
    script = [
        response("tool_use", tool_use("t1", "request_card_freeze", {"card_last4": "0000"})),
        response("end_turn", text("I couldn't find that card.")),
    ]
    result, messages, _ = run(db, script)
    assert result.tool_calls[0].is_error
    assert messages[-2]["content"][0]["is_error"] is True


def test_refusal_returns_safe_reply_and_runs_no_tools(db):
    script = [response("refusal", tool_use("t1", "create_support_ticket", {"category": "other", "summary": "x"}))]
    result, _, _ = run(db, script)
    assert result.reply == FALLBACK_REPLY
    assert result.tool_calls == []


def test_max_tokens_never_runs_partial_tool_calls(db):
    script = [response("max_tokens", tool_use("t1", "request_card_freeze", {"card_last4": "4821"}))]
    result, _, _ = run(db, script)
    assert result.reply == ERROR_REPLY and result.tool_calls == []


def test_schema_failure_is_retried_once(db):
    script = [
        response("schema_enforcement_failed"),
        response("end_turn", text("Recovered.")),
    ]
    result, _, client = run(db, script)
    assert result.reply == "Recovered."
    assert len(client.requests) == 2


def test_loop_stops_after_max_steps(db):
    looping = [response("tool_use", tool_use(f"t{i}", "get_card_status", {})) for i in range(3)]
    result, _, _ = run(db, looping, max_steps=3)
    assert result.stop_reason == "max_steps"
    assert result.reply == ERROR_REPLY
