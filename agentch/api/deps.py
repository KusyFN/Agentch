"""Request-scoped dependencies: DB connection, settings and scope-checked authentication."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator

from fastapi import Depends, HTTPException, Request

from agentch.auth import Principal, authenticate
from agentch.config import Settings
from agentch.db import connect
from agentch.storage import AudioStore
from agentch.timeutil import Clock

RECORDING_ID_PATTERN = r"^rec_[0-9a-f]{32}$"
SPEAKER_LABEL_PATTERN = r"^[A-Z]$"
SPEAKER_ID_PATTERN = r"^spk_[0-9a-f]{32}$"


def api_error(status_code: int, code: str, message: str, headers: dict[str, str] | None = None) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message}, headers=headers)


def get_connection(request: Request) -> Iterator[sqlite3.Connection]:
    conn = connect(request.app.state.settings.db_path)
    try:
        yield conn
    finally:
        conn.close()


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_store(request: Request) -> AudioStore:
    return request.app.state.store


def get_clock(request: Request) -> Clock:
    return request.app.state.clock


def check_bearer(conn: sqlite3.Connection, authorization: str | None, scope: str) -> Principal:
    """Single source of truth for bearer checks; used by dependencies and by the intake pre-parse middleware.

    Raises the same HTTPException (status, code, headers) in both places.
    """
    scheme, _, credentials = (authorization or "").partition(" ")
    credentials = credentials.strip()
    if scheme.lower() != "bearer" or not credentials:
        raise api_error(401, "missing_token", "Send 'Authorization: Bearer <token>'.", {"WWW-Authenticate": "Bearer"})
    principal = authenticate(conn, credentials)
    if principal is None:
        raise api_error(401, "invalid_token", "The token is unknown or revoked.", {"WWW-Authenticate": "Bearer"})
    if principal.scope != scope:
        raise api_error(403, "insufficient_scope", f"This endpoint requires a token with the '{scope}' scope.")
    return principal


def _require_scope(scope: str) -> Callable[..., Principal]:
    def dependency(request: Request, conn: sqlite3.Connection = Depends(get_connection)) -> Principal:
        return check_bearer(conn, request.headers.get("authorization"), scope)

    dependency.__name__ = f"require_{scope}_scope"
    return dependency


require_ingest = _require_scope("ingest")
require_read = _require_scope("read")
require_admin = _require_scope("admin")
