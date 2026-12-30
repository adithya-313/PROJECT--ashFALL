# File: scripts/make_llm_env.py
# Purpose: Write envs/llm.env, the secrets of the local Langfuse, once. Git ignores the file.
"""
What this file does
    Langfuse needs a database password, three secrets and the keys our copilot signs in with. This script draws them at
    random, so nobody has to invent any and none is ever in git. An existing file is kept: new secrets would lock the
    database that was made with the old ones.

Run it with: python -m scripts.make_llm_env
"""

from __future__ import annotations

import secrets
from pathlib import Path

__all__ = ["env_text", "write_once"]

ENV_PATH: Path = Path(__file__).resolve().parent.parent / "envs" / "llm.env"


def env_text() -> str:
    """The content of the file. Every call draws new secrets. Only letters and digits, so no value needs quotes."""
    database_password = secrets.token_hex(24)
    public_key, secret_key = f"pk-lf-{secrets.token_hex(16)}", f"sk-lf-{secrets.token_hex(16)}"
    values = {
        "POSTGRES_USER": "langfuse",
        "POSTGRES_PASSWORD": database_password,
        "POSTGRES_DB": "langfuse",
        # The copilot's job reads this file too, but its own DATABASE_URL in .env comes later and wins.
        "DATABASE_URL": f"postgresql://langfuse:{database_password}@langfuse-db:5432/langfuse",
        "LANGFUSE_PUBLIC_KEY": public_key,
        "LANGFUSE_SECRET_KEY": secret_key,
        "NEXTAUTH_URL": "http://localhost:3001",
        "NEXTAUTH_SECRET": secrets.token_hex(32),
        "SALT": secrets.token_hex(32),
        "ENCRYPTION_KEY": secrets.token_hex(32),
        "AUTH_DISABLE_SIGNUP": "true",
        # Langfuse makes this organization, project and user at its first start.
        "LANGFUSE_INIT_ORG_ID": "ashfall",
        "LANGFUSE_INIT_PROJECT_ID": "analyst-copilot",
        "LANGFUSE_INIT_PROJECT_PUBLIC_KEY": public_key,
        "LANGFUSE_INIT_PROJECT_SECRET_KEY": secret_key,
        "LANGFUSE_INIT_USER_EMAIL": "owner@ashfall.local",
        "LANGFUSE_INIT_USER_PASSWORD": secrets.token_hex(12),
    }
    return "".join(f"{name}={value}\n" for name, value in values.items())


def write_once(path: Path = ENV_PATH) -> bool:
    """Writes the file when there is none. Returns whether it was written. The secrets are never printed."""
    try:
        # "x" makes the file and fails when it exists, in one step.
        with path.open("x", encoding="utf-8", newline="\n") as file:
            file.write(env_text())
    except FileExistsError:
        return False
    return True


if __name__ == "__main__":
    print(f"{ENV_PATH}: {'written' if write_once() else 'exists already, nothing changed'}")
