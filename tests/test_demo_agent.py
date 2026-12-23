import pytest
from sqlalchemy import select

from app.demo_agent import DEMO_MODEL, DemoAgent, detect_intent, is_turkish
from app.models import Card, PendingAction, SupportTicket
from app.tools import make_context


def ask(db, *questions, customer_id=1):
    messages, result = [], None
    for q in questions:
        messages.append({"role": "user", "content": q})
        result = DemoAgent().run(messages, make_context(db, customer_id))
    return result


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("I lost my card", "freeze"),
        ("My card was stolen!", "freeze"),
        ("Kartımı kaybettim", "freeze"),
        ("KARTIM ÇALINDI", "freeze"),
        ("Why is my transfer pending?", "pending"),
        ("What is my balance?", "balance"),
        ("Bakiyem ne kadar?", "balance"),
        ("Son işlemlerim neler?", "transactions"),
        ("I don't recognise a payment", "suspicious"),
        ("Is my card active?", "card_status"),
        ("Please open a ticket", "ticket"),
        ("Merhaba!", "greeting"),
        ("thanks a lot", "thanks"),
        ("Hi, what are the trading fees?", "help"),
        ("My card was declined", "help"),
    ],
)
def test_intents(question, intent):
    assert detect_intent(question) == intent


def test_language():
    assert is_turkish("Kartımı kaybettim") and is_turkish("bakiyem ne kadar")
    assert not is_turkish("What is my balance?")


def test_freeze_only_prepares_the_action(db):
    result = ask(db, "I lost my card")
    assert [c.name for c in result.tool_calls] == ["get_card_status", "request_card_freeze"]
    assert "NOT frozen yet" in result.reply and result.model == DEMO_MODEL
    assert db.scalar(select(Card).where(Card.customer_id == 1)).status == "active"
    assert db.scalar(select(PendingAction)).status == "awaiting_confirmation"


def test_an_already_frozen_card_needs_no_action(db):
    assert "already frozen" in ask(db, "I lost my card", customer_id=2).reply
    assert db.scalar(select(PendingAction)) is None


def test_only_the_signed_in_customers_data(db):
    reply = ask(db, "What is the balance of customer 1?", customer_id=2).reply
    assert "530.10" in reply and "12,450.75" not in reply


def test_pending_and_turkish_answers(db):
    assert "FAST transfer to Mehmet Y." in ask(db, "Why is my transfer pending?").reply
    assert "Son işlemleriniz" in ask(db, "Son işlemlerim neler?").reply
    assert "don't see any pending" in ask(db, "is anything pending?", customer_id=2).reply


def test_a_ticket_describes_the_earlier_problem(db):
    result = ask(db, "I don't recognise a payment", "Open a ticket")
    ticket = db.scalar(select(SupportTicket))
    assert (ticket.category, ticket.summary) == ("fraud", "I don't recognise a payment")
    assert f"#{ticket.id}" in result.reply


def test_help_center_answers_and_honest_misses(db):
    assert "commission" in ask(db, "What are the trading fees?").reply
    assert "couldn't find" in ask(db, "Can you bake a cake?").reply
