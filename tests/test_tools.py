import json

from sqlalchemy import select

from app.models import Card, PendingAction, SupportTicket
from app.tools import TOOL_DEFINITIONS, make_context, run_tool

AYSE, CAN = 1, 2


def call(db, customer_id, name, **kwargs):
    outcome = run_tool(name, kwargs, make_context(db, customer_id))
    return outcome, (json.loads(outcome.content) if not outcome.is_error else None)


def test_every_tool_schema_is_strict_and_closed():
    for tool in TOOL_DEFINITIONS:
        assert tool["strict"] is True
        schema = tool["input_schema"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


def test_balances_only_show_own_accounts(db):
    _, data = call(db, AYSE, "get_account_balances")
    assert {a["kind"] for a in data["accounts"]} == {"cash", "investment"}
    _, data = call(db, CAN, "get_account_balances")
    assert [a["balance"] for a in data["accounts"]] == ["530.10"]


def test_transactions_are_newest_first_and_filterable(db):
    _, data = call(db, AYSE, "list_recent_transactions", limit=10, status="any")
    dates = [t["date"] for t in data["transactions"]]
    assert dates == sorted(dates, reverse=True)
    _, pending = call(db, AYSE, "list_recent_transactions", limit=10, status="pending")
    assert [t["description"] for t in pending["transactions"]] == ["FAST transfer to Mehmet Y."]


def test_transaction_limit_is_clamped(db):
    _, data = call(db, AYSE, "list_recent_transactions", limit=500, status="any")
    assert len(data["transactions"]) <= 20


def test_freeze_creates_pending_action_but_does_not_freeze(db):
    _, data = call(db, AYSE, "request_card_freeze", card_last4="4821")
    assert data["result"] == "awaiting_customer_confirmation"
    card = db.scalar(select(Card).where(Card.last4 == "4821"))
    assert card.status == "active"  # still active until the customer confirms
    action = db.get(PendingAction, data["pending_action_id"])
    assert action.action == "freeze_card" and action.customer_id == AYSE


def test_cannot_freeze_someone_elses_card(db):
    outcome, _ = call(db, AYSE, "request_card_freeze", card_last4="7710")  # Can's card
    assert outcome.is_error
    assert db.scalars(select(PendingAction)).all() == []


def test_freezing_an_already_frozen_card(db):
    _, data = call(db, CAN, "request_card_freeze", card_last4="7710")
    assert data["result"] == "already_frozen"


def test_support_ticket_is_created(db):
    _, data = call(db, AYSE, "create_support_ticket", category="fraud", summary="Unknown 1999.99 TRY charge")
    ticket = db.get(SupportTicket, data["ticket_id"])
    assert ticket.category == "fraud" and ticket.customer_id == AYSE


def test_bad_category_and_unknown_tool_return_errors(db):
    outcome, _ = call(db, AYSE, "create_support_ticket", category="lottery", summary="x")
    assert outcome.is_error
    outcome, _ = call(db, AYSE, "transfer_all_money")
    assert outcome.is_error and "Unknown tool" in outcome.content


def test_wrong_arguments_return_error_instead_of_crashing(db):
    # Even if the model tries to pick another customer, the tool rejects the extra argument.
    outcome = run_tool("get_account_balances", {"customer_id": CAN}, make_context(db, AYSE))
    assert outcome.is_error
