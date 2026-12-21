"""Application settings, read from environment variables (or a local .env file)."""

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Tiny .env loader so we don't need an extra dependency."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./support_agent.db")
    model: str = os.getenv("CLAUDE_MODEL", "claude-opus-5-6")
    effort: str = os.getenv("CLAUDE_EFFORT", "medium")
    max_agent_steps: int = int(os.getenv("MAX_AGENT_STEPS", "8"))
    max_tokens: int = int(os.getenv("MAX_TOKENS", "16000"))


settings = Settings()
