# Fintech Support Agent

An AI customer-support agent for a digital banking and investing app. It answers questions from the help center, looks up the signed-in customer's balances, transactions and cards with tools, and hands cases to a human when it should. Sensitive actions (freezing a card) only run after the customer confirms them.

Built with **Python, FastAPI, SQLAlchemy, PostgreSQL/SQLite, and the Claude API (tool use)**, with tests, Docker and GitHub Actions CI.

![CI](https://github.com/Abdulkadir-252/fintech-support-agent/actions/workflows/ci.yml/badge.svg)

**Live demo:** https://fintech-support-agent.onrender.com (free hosting: the first visit after a quiet spell takes about a minute)

The live demo has no API key, so a small set of built-in rules (`app/demo_agent.py`) answers common questions with the same tools and the same safety checks. The page says when that is happening. With a key, Claude answers.

## What it does

```
Customer: I lost my card!
Agent:    (calls get_card_status → request_card_freeze → search_help_center)
          I've started freezing your card ending in 4821. Please tap Confirm in
          the app to finish. If you need a replacement, I can open a ticket.
          [Confirm]  ← customer confirms, card is frozen
```

| Tool | What it does | Runs |
|---|---|---|
| `search_help_center` | Searches help articles (BM25 ranking) | immediately |
| `get_account_balances` | Cash and investment balances | immediately |
| `list_recent_transactions` | Latest transactions, filter by status | immediately |
| `get_card_status` | Cards and whether they are frozen | immediately |
| `request_card_freeze` | Creates a freeze request | **only after customer confirms** |
| `create_support_ticket` | Hands the case to a human | immediately |

## Architecture

```
Browser chat ──► FastAPI /chat ──► SupportAgent (tool-use loop) ──► Claude API
                     │                     │
                     │                     └─► tools.py ──► PostgreSQL / SQLite
                     │                                      knowledge_base/*.md
                     └─► /actions/{id}/confirm  (human-in-the-loop for sensitive actions)
```

## Design decisions

- **The model never chooses whose data it sees.** The customer id comes from the authenticated request and is bound into every tool. A prompt like "show me customer 42's balance" cannot work, and a test proves it.
- **Sensitive actions need confirmation.** `request_card_freeze` only creates a `PendingAction`. The card is frozen by `/actions/{id}/confirm`, which checks ownership and rejects double confirmation.
- **Safe stopping.** The loop runs tools only when the model stops with `tool_use`. On `max_tokens`, `refusal` or any unexpected stop, partial tool calls are never executed. A step limit stops runaway loops.
- **Strict tool schemas** (`strict: true`, `additionalProperties: false`), so the API validates every tool input.
- **Errors go back to the model** as `is_error` tool results, so it can recover (for example, "no card ending in 0000").
- **Refusal fallback** is enabled, so a declined request is retried on a fallback model instead of failing.
- **Testable without an API key.** The Claude client is injected; tests use a scripted fake client.

## Run it locally

Requires Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
pytest -q                         # 58 tests, no API key needed
```

To chat with the real agent, give it Claude credentials:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

For an API key, copy `.env.example` to `.env` and put the key there. Then start the server:

```bash
uvicorn app.main:app --reload
```

Open http://localhost:8000 and pick a demo customer (Ayşe or Can). API docs: http://localhost:8000/docs

The default model is `claude-opus-5-6` (needs 30-day data retention on the account). Change it with `CLAUDE_MODEL` in `.env`.

## Run with Docker + PostgreSQL

```bash
docker compose up --build
```

## Tests

| File | Covers |
|---|---|
| `tests/test_tools.py` | Data isolation between customers, freeze needs confirmation, error handling |
| `tests/test_agent.py` | Tool loop, parallel tool calls, refusal, `max_tokens`, schema-failure retry, step limit |
| `tests/test_api.py` | Full freeze flow over HTTP, ownership checks, conversation isolation, AI-service outages |
| `tests/test_demo_agent.py` | Built-in rules: intents in English and Turkish, data isolation, freeze needs confirmation |
| `tests/test_knowledge.py` | Help-center search ranking |

## Ideas for next steps

- Real authentication (JWT) instead of the demo `X-Customer-Id` header
- Store conversations in Redis/PostgreSQL instead of memory
- Replace BM25 with embeddings + pgvector
- Stream replies to the browser
- An evaluation set of real support questions to measure answer quality
