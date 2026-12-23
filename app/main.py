"""FastAPI app: chat endpoint, confirmation endpoint for sensitive actions, and a demo UI."""

import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import anthropic
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent import SupportAgent, build_default_agent
from app.db import get_db
from app.demo_agent import DEMO_MODEL, DemoAgent
from app.models import Card, Customer, PendingAction
from app.seed import init_db
from app.tools import make_context

STATIC = Path(__file__).resolve().parent / "static"
MAX_CONVERSATIONS = 1000
BAD_KEY = "The AI service rejected its API key. Check ANTHROPIC_API_KEY (see README)."


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Fintech Support Agent", version="1.0.0", lifespan=lifespan)

# Security headers on every response. The demo page loads only its own inline script and style;
# the interactive API docs (/docs, /redoc) load Swagger from a CDN, so they skip the content policy.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=()",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
}
CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; "
    "form-action 'self'; object-src 'none'"
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.update(SECURITY_HEADERS)
    if not request.url.path.startswith(("/docs", "/redoc")):
        response.headers["Content-Security-Policy"] = CSP
    return response

# In-memory conversation store: {(customer_id, conversation_id): messages}.
# Fine for a demo; in production this would live in Redis or the database.
_conversations: dict[tuple[int, str], list[dict[str, Any]]] = {}
_lock = threading.Lock()


# ------------------------------------------------------------------ dependencies

_agent: SupportAgent | None = None


def get_agent() -> SupportAgent:
    global _agent
    if _agent is None:
        _agent = build_default_agent()
    return _agent


def current_customer(
    db: Annotated[Session, Depends(get_db)],
    x_customer_id: Annotated[int, Header(description="Demo auth: the signed-in customer id")],
) -> Customer:
    """Stand-in for real authentication (in production: a verified JWT / session)."""
    customer = db.get(Customer, x_customer_id)
    if customer is None:
        raise HTTPException(status_code=401, detail="Unknown customer")
    return customer


# ------------------------------------------------------------------ schemas


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None


class ToolCallOut(BaseModel):
    name: str
    input: dict[str, Any]
    is_error: bool


class PendingActionOut(BaseModel):
    id: int
    action: str
    target_id: int
    status: str


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    stop_reason: str
    tool_calls: list[ToolCallOut]
    pending_actions: list[PendingActionOut]
    demo: bool = False  # True when the built-in rules answered because no API credentials are set


# ------------------------------------------------------------------ routes


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/icon.svg", include_in_schema=False)
def icon() -> FileResponse:
    return FileResponse(STATIC / "icon.svg", media_type="image/svg+xml")


@app.get("/preview.jpg", include_in_schema=False)
def preview() -> FileResponse:
    return FileResponse(STATIC / "preview.jpg", media_type="image/jpeg")


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


def _pending(db: Session, customer_id: int) -> list[PendingActionOut]:
    rows = db.scalars(
        select(PendingAction).where(
            PendingAction.customer_id == customer_id, PendingAction.status == "awaiting_confirmation"
        )
    ).all()
    return [PendingActionOut(id=r.id, action=r.action, target_id=r.target_id, status=r.status) for r in rows]


@app.post("/chat", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    customer: Annotated[Customer, Depends(current_customer)],
    db: Annotated[Session, Depends(get_db)],
    agent: Annotated[SupportAgent, Depends(get_agent)],
) -> ChatResponse:
    conversation_id = body.conversation_id or uuid.uuid4().hex
    key = (customer.id, conversation_id)
    with _lock:
        if key not in _conversations and len(_conversations) >= MAX_CONVERSATIONS:
            _conversations.pop(next(iter(_conversations)))
        messages = _conversations.setdefault(key, [])
    messages.append({"role": "user", "content": body.message})

    try:
        result = agent.run(messages, make_context(db, customer.id))
    except anthropic.APIConnectionError:
        messages.pop()
        raise HTTPException(status_code=503, detail="The AI service is unreachable. Please try again.")
    except anthropic.AuthenticationError:
        messages.pop()
        raise HTTPException(status_code=503, detail=BAD_KEY)
    except TypeError as exc:
        # The SDK raises TypeError when no credentials are set at all.
        if "authentication method" not in str(exc):
            raise
        # Then a few fixed rules answer instead, and the page says so.
        result = DemoAgent().run(messages, make_context(db, customer.id))
    except anthropic.APIStatusError as exc:
        messages.pop()
        raise HTTPException(status_code=502, detail=f"The AI service returned an error ({exc.status_code}).")
    if result.stop_reason not in ("end_turn", "stop_sequence"):
        # Keep history valid for the next turn: drop the unanswered user message.
        while messages and messages[-1]["role"] == "user":
            messages.pop()

    return ChatResponse(
        conversation_id=conversation_id,
        reply=result.reply,
        stop_reason=result.stop_reason,
        tool_calls=[ToolCallOut(name=r.name, input=r.input, is_error=r.is_error) for r in result.tool_calls],
        pending_actions=_pending(db, customer.id),
        demo=result.model == DEMO_MODEL,
    )


@app.get("/actions", response_model=list[PendingActionOut])
def list_actions(
    customer: Annotated[Customer, Depends(current_customer)],
    db: Annotated[Session, Depends(get_db)],
) -> list[PendingActionOut]:
    return _pending(db, customer.id)


@app.post("/actions/{action_id}/confirm", response_model=PendingActionOut)
def confirm_action(
    action_id: int,
    customer: Annotated[Customer, Depends(current_customer)],
    db: Annotated[Session, Depends(get_db)],
) -> PendingActionOut:
    action = db.get(PendingAction, action_id)
    if action is None or action.customer_id != customer.id:
        raise HTTPException(status_code=404, detail="Action not found")
    if action.status != "awaiting_confirmation":
        raise HTTPException(status_code=409, detail=f"Action is already {action.status}")

    if action.action == "freeze_card":
        card = db.get(Card, action.target_id)
        if card is None or card.customer_id != customer.id:
            raise HTTPException(status_code=404, detail="Card not found")
        card.status = "frozen"
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported action {action.action}")

    action.status = "completed"
    db.commit()
    return PendingActionOut(id=action.id, action=action.action, target_id=action.target_id, status=action.status)
