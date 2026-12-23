import pytest
from fastapi.testclient import TestClient

from app import main
from app.agent import SupportAgent
from app.db import get_db
from tests.conftest import FakeClient, response, text, tool_use


@pytest.fixture()
def client(db, monkeypatch):
    monkeypatch.setattr(main, "init_db", lambda: None)  # tests use their own in-memory DB
    main._conversations.clear()
    fake = FakeClient([])
    main.app.dependency_overrides[get_db] = lambda: db
    main.app.dependency_overrides[main.get_agent] = lambda: SupportAgent(fake)
    with TestClient(main.app) as c:
        c.fake = fake
        yield c
    main.app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_chat_requires_a_known_customer(client):
    r = client.post("/chat", json={"message": "hi"}, headers={"X-Customer-Id": "999"})
    assert r.status_code == 401


def test_full_freeze_flow(client):
    client.fake.beta.messages.responses.extend(
        [
            response("tool_use", tool_use("t1", "request_card_freeze", {"card_last4": "4821"})),
            response("end_turn", text("Please confirm the freeze in the app.")),
        ]
    )
    r = client.post("/chat", json={"message": "I lost my card"}, headers={"X-Customer-Id": "1"})
    assert r.status_code == 200
    body = r.json()
    assert body["tool_calls"][0]["name"] == "request_card_freeze"
    [action] = body["pending_actions"]

    # Another customer cannot confirm it.
    assert client.post(f"/actions/{action['id']}/confirm", headers={"X-Customer-Id": "2"}).status_code == 404

    done = client.post(f"/actions/{action['id']}/confirm", headers={"X-Customer-Id": "1"})
    assert done.json()["status"] == "completed"
    # Confirming twice is rejected.
    assert client.post(f"/actions/{action['id']}/confirm", headers={"X-Customer-Id": "1"}).status_code == 409


def test_conversation_history_is_kept_between_turns(client):
    client.fake.beta.messages.responses.extend(
        [response("end_turn", text("Hi Ayşe!")), response("end_turn", text("Still here."))]
    )
    first = client.post("/chat", json={"message": "hello"}, headers={"X-Customer-Id": "1"}).json()
    client.post(
        "/chat",
        json={"message": "again", "conversation_id": first["conversation_id"]},
        headers={"X-Customer-Id": "1"},
    )
    sent = client.fake.requests[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]


def test_conversations_are_isolated_per_customer(client):
    client.fake.beta.messages.responses.extend(
        [response("end_turn", text("one")), response("end_turn", text("two"))]
    )
    first = client.post("/chat", json={"message": "secret"}, headers={"X-Customer-Id": "1"}).json()
    client.post(
        "/chat",
        json={"message": "hi", "conversation_id": first["conversation_id"]},
        headers={"X-Customer-Id": "2"},
    )
    assert len(client.fake.requests[1]["messages"]) == 1  # customer 2 does not see customer 1's chat


def test_ai_service_down_returns_503_and_keeps_history_clean(client):
    import anthropic
    import httpx

    def boom(**_):
        raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))

    client.fake.beta.messages.create = boom
    r = client.post("/chat", json={"message": "hi", "conversation_id": "c1"}, headers={"X-Customer-Id": "1"})
    assert r.status_code == 503
    assert main._conversations[(1, "c1")] == []


def test_without_credentials_the_built_in_rules_answer(client):
    def no_creds(**_):
        raise TypeError("Could not resolve authentication method. Expected one of api_key ...")

    client.fake.beta.messages.create = no_creds
    r = client.post("/chat", json={"message": "What is my balance?"}, headers={"X-Customer-Id": "1"})
    assert r.status_code == 200
    body = r.json()
    assert body["demo"] is True
    assert "12,450.75 TRY" in body["reply"]
    assert [m["role"] for m in main._conversations[(1, body["conversation_id"])]] == ["user", "assistant"]


def test_a_rejected_key_is_an_error_not_a_demo(client):
    import anthropic
    import httpx

    def rejected(**_):
        request = httpx.Request("POST", "https://api.anthropic.com")
        raise anthropic.AuthenticationError("bad key", response=httpx.Response(401, request=request), body=None)

    client.fake.beta.messages.create = rejected
    r = client.post("/chat", json={"message": "hi"}, headers={"X-Customer-Id": "1"})
    assert r.status_code == 503 and "API key" in r.json()["detail"]


def test_claude_answers_are_not_marked_as_demo(client):
    client.fake.beta.messages.responses.append(response("end_turn", text("Hi!")))
    r = client.post("/chat", json={"message": "hi"}, headers={"X-Customer-Id": "1"})
    assert r.json()["demo"] is False


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Support Agent" in r.text
