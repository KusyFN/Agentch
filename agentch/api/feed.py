"""Separate, opt-in HTTP surface of the incremental transcript feed (docs/transcript-feed.md).

It is its own FastAPI application, served only by ``agentch serve-feed`` on a loopback address, and is never
mounted into the main API (agentch.api.app.create_app), so the Compose-published API and every existing route,
token and response stay exactly as before. It has three read-only routes (head, page and source validity) and
accepts only the feed's own credential
(agentch.transcript_feed.authenticate); ingest, read and admin tokens are refused like unknown tokens. It never
creates, migrates or configures the archive: it opens it strictly read-only (SQLite mode=ro), the main API or
worker owns the schema, and this process refuses to start unless the archive already has the current schema
version. Every response, errors included, carries Cache-Control: no-store, and nothing here logs a response body.
"""

from __future__ import annotations

import ipaddress
import sqlite3
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse

from agentch import __version__, transcript_feed
from agentch.api.deps import api_error
from agentch.auday_async import NO_STORE_HEADERS
from agentch.config import ConfigError, Settings
from agentch.db import SCHEMA_VERSION, connect_readonly
from agentch.transcript_feed import FeedError, FeedPrincipal

FEED_PATH = "/v1/feed/transcripts"


def _connection(request: Request) -> Iterator[sqlite3.Connection]:
    # mode=ro: a request can never create an archive at the configured path, nor write to an existing one.
    conn = connect_readonly(request.app.state.settings.db_path)
    try:
        yield conn
    finally:
        conn.close()


def require_feed_credential(request: Request, conn: sqlite3.Connection = Depends(_connection)) -> FeedPrincipal:
    scheme, _, credentials = (request.headers.get("authorization") or "").partition(" ")
    credentials = credentials.strip()
    challenge = {"WWW-Authenticate": "Bearer", **NO_STORE_HEADERS}
    if scheme.lower() != "bearer" or not credentials:
        raise api_error(401, "missing_token", "Send 'Authorization: Bearer <feed credential>'.", challenge)
    principal = transcript_feed.authenticate(conn, credentials)
    if principal is None:
        raise api_error(401, "invalid_token", "The feed credential is unknown or revoked.", challenge)
    return principal


def _refused(exc: FeedError) -> HTTPException:
    return api_error(exc.status, exc.code, exc.message, NO_STORE_HEADERS)


router = APIRouter(prefix=FEED_PATH)


@router.get("/head")
def feed_head(
    principal: FeedPrincipal = Depends(require_feed_credential),
    conn: sqlite3.Connection = Depends(_connection),
) -> JSONResponse:
    """Bootstrap: the activation and head cursors. No recording ids, no text."""
    try:
        body = transcript_feed.read_head(conn, principal)
    except FeedError as exc:
        raise _refused(exc) from exc
    return JSONResponse(status_code=200, content=body, headers=NO_STORE_HEADERS)


@router.get("")
def feed_page(
    cursor: str = Query(min_length=1, max_length=transcript_feed.MAX_CURSOR_LENGTH),
    limit: int = Query(default=transcript_feed.DEFAULT_PAGE_ITEMS, ge=1, le=transcript_feed.MAX_PAGE_ITEMS),
    max_text_bytes: int = Query(
        default=transcript_feed.DEFAULT_PAGE_TEXT_BYTES,
        ge=transcript_feed.MIN_PAGE_TEXT_BYTES, le=transcript_feed.MAX_PAGE_TEXT_BYTES,
    ),
    principal: FeedPrincipal = Depends(require_feed_credential),
    conn: sqlite3.Connection = Depends(_connection),
) -> JSONResponse:
    """Transcripts completed after ``cursor``, oldest completion first. ``cursor`` is required: no implicit start."""
    try:
        body: dict[str, Any] = transcript_feed.read_page(
            conn, principal, cursor=cursor, limit=limit, max_text_bytes=max_text_bytes
        )
    except FeedError as exc:
        raise _refused(exc) from exc
    return JSONResponse(status_code=200, content=body, headers=NO_STORE_HEADERS)


@router.get("/validity")
def feed_validity(
    source_ids: str = Query(min_length=1, max_length=transcript_feed.MAX_VALIDITY_QUERY_LENGTH),
    principal: FeedPrincipal = Depends(require_feed_credential),
    conn: sqlite3.Connection = Depends(_connection),
) -> JSONResponse:
    """Current version and state of up to 50 comma-separated source ids. Never any text."""
    try:
        body = transcript_feed.read_validity(conn, principal, source_ids.split(","))
    except FeedError as exc:
        raise _refused(exc) from exc
    return JSONResponse(status_code=200, content=body, headers=NO_STORE_HEADERS)


def _require_current_schema(db_path: Path) -> None:
    try:
        conn = connect_readonly(db_path)
    except sqlite3.OperationalError as exc:
        raise ConfigError("the archive database does not exist yet; start the main API or worker first") from exc
    try:
        row = conn.execute("SELECT version FROM schema_meta").fetchone()
    except sqlite3.DatabaseError as exc:
        raise ConfigError("the archive database has no readable schema version") from exc
    finally:
        conn.close()
    if row is None or row["version"] != SCHEMA_VERSION:
        found = None if row is None else row["version"]
        raise ConfigError(
            f"the archive has schema version {found}, this build needs {SCHEMA_VERSION}; "
            "start the main API or worker once to upgrade it (the feed never migrates)"
        )


def create_feed_app(settings: Settings) -> FastAPI:
    """Refuses unless AGENTCH_TRANSCRIPT_FEED_ENABLED is true and the archive already has the current schema."""
    if not settings.transcript_feed_enabled:
        raise ConfigError("the transcript feed is disabled; set AGENTCH_TRANSCRIPT_FEED_ENABLED=true to serve it")
    _require_current_schema(settings.db_path)
    app = FastAPI(
        title="Agentch transcript feed", version=__version__, docs_url=None, redoc_url=None, openapi_url=None
    )
    app.state.settings = settings
    app.include_router(router)

    @app.middleware("http")
    async def no_store(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        # Also covers framework responses (query validation errors, unknown paths), not only the route handlers.
        response = await call_next(request)
        response.headers.update(NO_STORE_HEADERS)
        return response

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


def require_loopback_host(host: str) -> str:
    """The feed binds only to a loopback address; any other host refuses to start (no public deployment)."""
    if host == "localhost":
        return host
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ConfigError(f"--host must be a loopback address such as 127.0.0.1, got {host!r}") from exc
    if not address.is_loopback:
        raise ConfigError(f"--host must be a loopback address such as 127.0.0.1, got {host!r}")
    return host
