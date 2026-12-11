"""Guards the intake route before Starlette parses (and spools) the multipart body.

Starlette spools the whole multipart body to disk before the endpoint and its
dependencies run, so without this middleware an unauthenticated client could make
the server read and store a body it would then reject. For POST on the intake
route only, this middleware, in order:

1. Checks the bearer token with the same ``check_bearer`` used by the
   ``require_ingest`` dependency (same 401/403 status, code and headers). No body
   bytes are read before this check passes.
2. Rejects a declared ``Content-Length`` that cannot fit within
   AGENTCH_MAX_UPLOAD_BYTES plus MULTIPART_OVERHEAD_ALLOWANCE_BYTES.
3. Counts the bytes actually received, so requests without Content-Length
   (chunked) or with an understated one are also cut off at the same cap with
   413 ``upload_too_large``.

This is an application-level bound. A reverse proxy in front of Agentch should
still enforce its own body-size and timeout limits (see docs).

Multipart part/field counts are bounded by Starlette's own defaults
(``max_files``/``max_fields``/``max_part_size`` for non-file parts); they are not
configurable through FastAPI's ``File``/``Form`` parameters, so they are not
overridden here. The total-byte cap bounds everything else.
"""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.formparsers import MultiPartException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agentch.api.deps import check_bearer
from agentch.api.ingest import INTAKE_METHOD, INTAKE_PATH, INTAKE_SCOPE
from agentch.auth import Principal
from agentch.db import connect

# Boundaries, part headers and the small text fields (model, source, recorded_at, ...).
MULTIPART_OVERHEAD_ALLOWANCE_BYTES = 64 * 1024


class _BodyTooLarge(MultiPartException):
    """Raised from the wrapped ``receive`` once the cap is crossed.

    Subclassing ``MultiPartException`` matters: Starlette's ``MultiPartParser``
    closes the ``SpooledTemporaryFile``s it already opened only for the exceptions
    it catches around its stream loop. Supported releases (>=0.40) catch
    ``MultiPartException`` there (newer ones catch more), so an interrupted body
    never leaves an open spool behind.
    """

    def __init__(self) -> None:
        super().__init__("Request body exceeds the configured upload cap.")


def request_byte_cap(max_upload_bytes: int) -> int:
    return max_upload_bytes + MULTIPART_OVERHEAD_ALLOWANCE_BYTES


def _effective_path(scope: Scope) -> str:
    # Same rule as Starlette's router (``get_route_path``): strip root_path only at a
    # segment boundary, so the guard matches exactly the requests the route serves.
    path: str = scope.get("path", "")
    root_path: str = scope.get("root_path", "")
    if not root_path or not path.startswith(root_path):
        return path
    if path == root_path:
        return ""
    if path[len(root_path)] == "/":
        return path[len(root_path) :]
    return path


def is_intake_request(scope: Scope) -> bool:
    return scope["type"] == "http" and scope.get("method") == INTAKE_METHOD and _effective_path(scope) == INTAKE_PATH


class UploadSizeLimitMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not is_intake_request(scope):
            await self.app(scope, receive, send)
            return

        # Read at request time: tests and operators may replace app.state.settings.
        settings = scope["app"].state.settings
        headers = Headers(scope=scope)

        try:
            await run_in_threadpool(_authorize, settings.db_path, headers.get("authorization"))
        except HTTPException as exc:
            await _error(exc.status_code, exc.detail, exc.headers)(scope, receive, send)
            return

        cap = request_byte_cap(settings.max_upload_bytes)
        too_large = _too_large_response(settings.max_upload_bytes)
        declared = _declared_content_length(headers)
        if declared is not None and declared > cap:
            await too_large(scope, receive, send)
            return

        state = {"received": 0, "exceeded": False, "started": False}

        async def limited_receive() -> Message:
            if state["exceeded"]:
                raise _BodyTooLarge("multipart request byte limit exceeded")
            message = await receive()
            if message["type"] == "http.request":
                state["received"] += len(message.get("body", b""))
                if state["received"] > cap:
                    state["exceeded"] = True
                    raise _BodyTooLarge("multipart request byte limit exceeded")
            return message

        async def guarded_send(message: Message) -> None:
            # Once the cap is hit, whatever the framework makes of the aborted body
            # (e.g. a 400 parse error) is replaced by the 413 below.
            if state["exceeded"]:
                return
            if message["type"] == "http.response.start":
                state["started"] = True
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception:
            if not state["exceeded"]:
                raise
        if state["exceeded"] and not state["started"]:
            await too_large(scope, receive, send)


def _authorize(db_path: Any, authorization: str | None) -> Principal:
    conn = connect(db_path)
    try:
        return check_bearer(conn, authorization, INTAKE_SCOPE)
    finally:
        conn.close()


def _error(status_code: int, detail: Any, headers: dict[str, str] | None = None) -> JSONResponse:
    # Same body shape as FastAPI's default HTTPException handler: {"detail": ...}.
    return JSONResponse(status_code=status_code, content={"detail": detail}, headers=headers)


def _too_large_response(max_upload_bytes: int) -> JSONResponse:
    return _error(
        413,
        {"code": "upload_too_large", "message": f"The file exceeds {max_upload_bytes} bytes."},
        {"Connection": "close"},
    )


def _declared_content_length(headers: Headers) -> int | None:
    value = headers.get("content-length")
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None
