"""Bearer tokens with exactly one scope each.

Scopes are deliberately disjoint: an ingest token cannot read, a read token
cannot write or administer, and an admin token cannot read transcripts through
the agent API. Only SHA-256 digests of tokens are stored; tokens are 256-bit
random values, so a fast hash is sufficient.
"""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
from dataclasses import dataclass

from agentch.db import transaction
from agentch.textutil import clean_text

SCOPES = ("ingest", "read", "admin")
TOKEN_PREFIX = "agentch_"
_MAX_TOKEN_LENGTH = 200


@dataclass(frozen=True)
class Principal:
    token_id: int
    name: str
    scope: str


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_token(conn: sqlite3.Connection, *, name: str, scope: str, now_ms: int) -> tuple[int, str]:
    """Creates a token and returns (token_id, plaintext). The plaintext is not stored anywhere."""
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}")
    cleaned_name = clean_text(name)
    if not cleaned_name or len(cleaned_name) > 64:
        raise ValueError("token name must be 1-64 visible characters")
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    with transaction(conn):
        cursor = conn.execute(
            "INSERT INTO api_tokens (name, scope, token_sha256, created_at_ms) VALUES (?, ?, ?, ?)",
            (cleaned_name, scope, hash_token(token), now_ms),
        )
    return int(cursor.lastrowid), token


def revoke_token(conn: sqlite3.Connection, token_id: int, now_ms: int) -> bool:
    with transaction(conn):
        cursor = conn.execute(
            "UPDATE api_tokens SET revoked_at_ms = ? WHERE id = ? AND revoked_at_ms IS NULL",
            (now_ms, token_id),
        )
    return cursor.rowcount == 1


def list_tokens(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT id, name, scope, created_at_ms, revoked_at_ms FROM api_tokens ORDER BY id"
    ).fetchall()


def authenticate(conn: sqlite3.Connection, presented_token: str) -> Principal | None:
    if not presented_token.startswith(TOKEN_PREFIX) or len(presented_token) > _MAX_TOKEN_LENGTH:
        return None
    row = conn.execute(
        "SELECT id, name, scope FROM api_tokens WHERE token_sha256 = ? AND revoked_at_ms IS NULL",
        (hash_token(presented_token),),
    ).fetchone()
    if row is None:
        return None
    return Principal(token_id=row["id"], name=row["name"], scope=row["scope"])
