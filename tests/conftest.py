import os
from types import SimpleNamespace

import pytest
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy import create_engine

os.environ.setdefault("DATABASE_URL", "sqlite://")  # never touch a real DB in tests

from app.db import Base  # noqa: E402
from app.seed import seed  # noqa: E402


def text(t: str):
    return SimpleNamespace(type="text", text=t)


def tool_use(id_: str, name: str, input_: dict):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=input_)


def response(stop_reason: str, *content, model: str = "claude-opus-5-6"):
    return SimpleNamespace(stop_reason=stop_reason, content=list(content), model=model)


class FakeMessages:
    """Returns scripted responses in order and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **kwargs):
        # Copy messages: the agent mutates the same list later.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self.responses:
            raise AssertionError("FakeClient ran out of scripted responses")
        return self.responses.pop(0)


class FakeClient:
    def __init__(self, responses):
        self.beta = SimpleNamespace(messages=FakeMessages(responses))

    @property
    def requests(self):
        return self.beta.messages.requests


@pytest.fixture()
def db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    with Session() as session:
        seed(session)
        yield session
