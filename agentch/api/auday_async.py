"""Native Auday async status and result routes (opt-in; see agentch.auday_async, docs/auday-async.md).

* ``POST /v1/audio/transcriptions/jobs/{task_id}/status``: no bearer; the random task id is the capability.
  Optional ``wait_seconds`` (query string, JSON body, or form field), bounded server-side.
* ``GET /v1/audio/transcriptions/jobs/{task_id}/result``: ``X-Auday-Result-Token`` AND the bearer of the
  same active ``ingest`` token that uploaded the audio.

When the mode is disabled, or for any malformed, unknown, expired, revoked or foreign task, both answer the
same 404 ``task_not_found``. Every response carries ``Cache-Control: no-store``. Neither route can start
transcription or call a provider.
"""

from __future__ import annotations

import json
import math
import sqlite3
from typing import Any
from urllib.parse import parse_qs

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from agentch.api.deps import check_bearer, get_connection
from agentch.auday_async import (
    NO_STORE_HEADERS,
    RESULT_TOKEN_HEADER,
    TASK_ID_PATTERN,
    AsyncError,
    AsyncRuntime,
    not_found,
    task_result,
    task_status,
)
from agentch.config import Settings
from agentch.db import connect
from agentch.timeutil import to_ms

router = APIRouter()
JOBS_PREFIX = "/v1/audio/transcriptions/jobs"
STATUS_PATH = JOBS_PREFIX + "/{task_id}/status"
RESULT_PATH = JOBS_PREFIX + "/{task_id}/result"
STATUS_BODY_MAX_BYTES = 4096


def error_response(exc: AsyncError | HTTPException) -> JSONResponse:
    if isinstance(exc, AsyncError):
        detail: Any = {"code": exc.code, "message": exc.message}
        extra = exc.headers or {}
    else:
        detail, extra = exc.detail, exc.headers or {}
    return JSONResponse(status_code=exc.status_code, content={"detail": detail},
                        headers={**extra, **NO_STORE_HEADERS})


def _runtime(request: Request) -> AsyncRuntime | None:
    settings: Settings = request.app.state.settings
    runtime: AsyncRuntime | None = getattr(request.app.state, "auday_async", None)
    return runtime if settings.auday_async_enabled and runtime is not None else None


def _rate_limited() -> JSONResponse:
    return error_response(AsyncError(429, "rate_limited", "Too many requests; retry shortly.", {"Retry-After": "1"}))


@router.post(STATUS_PATH, include_in_schema=False)
async def auday_task_status(request: Request, task_id: str) -> Response:
    runtime = _runtime(request)
    if runtime is None or not TASK_ID_PATTERN.match(task_id):
        return error_response(not_found())
    if not runtime.limiter.allow():
        return _rate_limited()
    settings: Settings = request.app.state.settings
    try:
        wait = await _wait_seconds(request, settings.auday_async_status_max_wait_seconds)
    except AsyncError as exc:
        return error_response(exc)
    clock = request.app.state.clock
    body = await run_in_threadpool(_status_blocking, settings, runtime, task_id, wait, lambda: to_ms(clock()))
    if body is None:
        return error_response(not_found())
    return JSONResponse(status_code=200, content=body, headers=NO_STORE_HEADERS)


def _status_blocking(settings: Settings, runtime: AsyncRuntime, task_id: str, wait: float, now_ms: Any) -> Any:
    conn = connect(settings.db_path)
    try:
        return task_status(conn, runtime, task_id, wait_seconds=wait, now_ms=now_ms)
    finally:
        conn.close()


async def _wait_seconds(request: Request, ceiling: float) -> float:
    """Parses an optional wait_seconds; absent means no wait. Clamped to the server ceiling."""
    declared = request.headers.get("content-length")
    if declared is not None and declared.strip().isdigit() and int(declared) > STATUS_BODY_MAX_BYTES:
        raise AsyncError(413, "status_body_too_large", f"The status request body exceeds {STATUS_BODY_MAX_BYTES} bytes.")
    raw = b""
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > STATUS_BODY_MAX_BYTES:
            raise AsyncError(413, "status_body_too_large",
                             f"The status request body exceeds {STATUS_BODY_MAX_BYTES} bytes.")
    value: Any = request.query_params.get("wait_seconds")
    if raw.strip():
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        try:
            if content_type == "application/json":
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("not an object")
                value = parsed.get("wait_seconds", value)
            elif content_type == "application/x-www-form-urlencoded":
                fields = parse_qs(raw.decode("utf-8"), keep_blank_values=True, max_num_fields=20)
                value = fields.get("wait_seconds", [value])[-1]
            elif content_type == "multipart/form-data":
                request._body = raw  # Starlette replays a cached body into request.form()
                form = await request.form(max_files=0, max_fields=20)
                field_value = form.get("wait_seconds")
                value = field_value if isinstance(field_value, str) else value
            # Any other body is ignored: the status call needs no body.
        except Exception as exc:  # noqa: BLE001 - any malformed status body is a 422, never a 500
            raise AsyncError(422, "invalid_status_request", "The status request body could not be parsed.") from exc
    if value is None or value == "":
        return 0.0
    try:
        if isinstance(value, bool):
            raise ValueError("boolean")
        seconds = float(value)
    except (TypeError, ValueError) as exc:
        raise AsyncError(422, "invalid_wait_seconds", "wait_seconds must be a number of seconds.") from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise AsyncError(422, "invalid_wait_seconds", "wait_seconds must be a finite, non-negative number.")
    return min(seconds, ceiling)


@router.get(RESULT_PATH, include_in_schema=False)
def auday_task_result(
    request: Request, task_id: str, conn: sqlite3.Connection = Depends(get_connection)
) -> Response:
    runtime = _runtime(request)
    if runtime is None:
        return error_response(not_found())
    if not runtime.limiter.allow():
        return _rate_limited()
    try:
        principal = check_bearer(conn, request.headers.get("authorization"), "ingest")
    except HTTPException as exc:
        return error_response(exc)
    if not TASK_ID_PATTERN.match(task_id):
        return error_response(not_found())
    try:
        body = task_result(
            conn, runtime.keys, task_id, request.headers.get(RESULT_TOKEN_HEADER),
            token_id=principal.token_id, now_ms=to_ms(request.app.state.clock()),
        )
    except AsyncError as exc:
        return error_response(exc)
    return JSONResponse(status_code=200, content=body, headers=NO_STORE_HEADERS)
