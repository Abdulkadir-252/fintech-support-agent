"""Tools the support agent can call.

Security rules (the core design idea of this project):
  1. The customer id NEVER comes from the model. It is bound from the authenticated
     request, so the agent cannot read another customer's data even if a user asks
     it to ("show me account 42's balance" fails by design).
  2. Read-only tools run immediately. Tools that change money or card state never run
     directly: they create a PendingAction the customer must confirm in the app.
  3. Every tool returns plain JSON text; errors come back as is_error results so the
     model can recover instead of crashing the conversation.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.knowledge import KnowledgeBase, default_kb
from app.models import Account, Card, PendingAction, SupportTicket, Transaction

TICKET_CATEGORIES = ["card", "transfer", "fraud", "investing", "account", "other"]


class ToolError(Exception):
    """Raised for an expected problem the model should be told about."""


@dataclass
class ToolContext:
    db: Session
    customer_id: int
    kb: KnowledgeBase


def _money(value: Decimal) -> str:
    return f"{value:.2f}"


# ---------------------------------------------------------------- implementations


def search_help_center(ctx: ToolContext, query: str) -> dict[str, Any]:
    hits = ctx.kb.search(query, limit=3)
    return {
        "results": [
            {"article": f"{a.source}/{a.title}", "text": a.body, "score": score}
            for a, score in hits
        ]
    }


def get_account_balances(ctx: ToolContext) -> dict[str, Any]:
    accounts = ctx.db.scalars(select(Account).where(Account.customer_id == ctx.customer_id)).all()
    return {
        "accounts": [
            {"account_id": a.id, "kind": a.kind, "currency": a.currency, "balance": _money(a.balance)}
            for a in accounts
        ]
    }


def list_recent_transactions(ctx: ToolContext, limit: int, status: str) -> dict[str, Any]:
    limit = max(1, min(limit, 20))
    query = (
        select(Transaction)
        .join(Account)
        .where(Account.customer_id == ctx.customer_id)
        .order_by(Transaction.created_at.desc())
        .limit(limit)
    )
    if status != "any":
        query = query.where(Transaction.status == status)
    rows = ctx.db.scalars(query).all()
    return {
        "transactions": [
            {
                "transaction_id": t.id,
                "date": t.created_at.date().isoformat(),
                "description": t.description,
                "amount": _money(t.amount),
                "currency": t.account.currency,
                "status": t.status,
            }
            for t in rows
        ]
    }


def get_card_status(ctx: ToolContext) -> dict[str, Any]:
    cards = ctx.db.scalars(select(Card).where(Card.customer_id == ctx.customer_id)).all()
    return {"cards": [{"card_id": c.id, "last4": c.last4, "status": c.status} for c in cards]}


def request_card_freeze(ctx: ToolContext, card_last4: str) -> dict[str, Any]:
    card = ctx.db.scalar(
        select(Card).where(Card.customer_id == ctx.customer_id, Card.last4 == card_last4)
    )
    if card is None:
        raise ToolError(f"No card ending in {card_last4} belongs to this customer.")
    if card.status == "frozen":
        return {"result": "already_frozen", "card_last4": card.last4}
    action = PendingAction(customer_id=ctx.customer_id, action="freeze_card", target_id=card.id)
    ctx.db.add(action)
    ctx.db.commit()
    return {
        "result": "awaiting_customer_confirmation",
        "pending_action_id": action.id,
        "card_last4": card.last4,
        "note": "The card is NOT frozen yet. Ask the customer to tap Confirm in the app.",
    }


def create_support_ticket(ctx: ToolContext, category: str, summary: str) -> dict[str, Any]:
    if category not in TICKET_CATEGORIES:
        raise ToolError(f"Unknown category '{category}'.")
    ticket = SupportTicket(customer_id=ctx.customer_id, category=category, summary=summary.strip()[:2000])
    ctx.db.add(ticket)
    ctx.db.commit()
    return {"result": "ticket_created", "ticket_id": ticket.id, "category": category}


# ---------------------------------------------------------------- tool schemas
# strict=True makes the API validate inputs against these schemas.

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "search_help_center",
        "description": (
            "Search the official help-center articles. Use this before answering any question "
            "about policies, fees, timings, limits or how a feature works. Answer only from what it returns."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Short search query in English."}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_account_balances",
        "description": "Get the signed-in customer's cash and investment account balances.",
        "strict": True,
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "list_recent_transactions",
        "description": "List the signed-in customer's most recent transactions, newest first.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "How many transactions to return (1-20)."},
                "status": {"type": "string", "enum": ["any", "completed", "pending", "failed"]},
            },
            "required": ["limit", "status"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_card_status",
        "description": "Get the signed-in customer's cards and whether each one is active or frozen.",
        "strict": True,
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "request_card_freeze",
        "description": (
            "Start freezing one of the customer's cards (lost, stolen, or suspicious use). "
            "This only creates a request; the customer must confirm it in the app before the card is frozen."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"card_last4": {"type": "string", "description": "Last 4 digits of the card."}},
            "required": ["card_last4"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_support_ticket",
        "description": (
            "Hand the case to a human support agent. Use it for fraud, replacement cards, transfers pending "
            "more than two business days, or anything you cannot resolve with the other tools."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": TICKET_CATEGORIES},
                "summary": {"type": "string", "description": "What happened and what the customer needs."},
            },
            "required": ["category", "summary"],
            "additionalProperties": False,
        },
    },
]

_IMPLEMENTATIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "search_help_center": search_help_center,
    "get_account_balances": get_account_balances,
    "list_recent_transactions": list_recent_transactions,
    "get_card_status": get_card_status,
    "request_card_freeze": request_card_freeze,
    "create_support_ticket": create_support_ticket,
}


@dataclass
class ToolOutcome:
    content: str
    is_error: bool = False


def run_tool(name: str, tool_input: dict[str, Any], ctx: ToolContext) -> ToolOutcome:
    """Execute one tool call and turn any failure into an error result for the model."""
    impl = _IMPLEMENTATIONS.get(name)
    if impl is None:
        return ToolOutcome(f"Unknown tool '{name}'.", is_error=True)
    try:
        result = impl(ctx, **tool_input)
    except ToolError as exc:
        return ToolOutcome(str(exc), is_error=True)
    except TypeError as exc:  # wrong or missing arguments
        return ToolOutcome(f"Invalid arguments for {name}: {exc}", is_error=True)
    return ToolOutcome(json.dumps(result, ensure_ascii=False))


def make_context(db: Session, customer_id: int, kb: KnowledgeBase | None = None) -> ToolContext:
    return ToolContext(db=db, customer_id=customer_id, kb=kb or default_kb())
