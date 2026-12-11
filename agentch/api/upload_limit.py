"""Rejects oversized intake requests before multipart parsing starts.

Starlette spools the whole multipart body to disk before the endpoint runs, so
the streaming size check in agentch.intake only applies after that work is done.
When the client declares Content-Length, this middleware rejects a body that
cannot fit within AGENTCH_MAX_UPLOAD_BYTES (plus a small allowance for multipart
headers and form fields) without reading it. Requests without Content-Length
(chunked encoding) fall through to the streaming check in stage_upload.
"""

from __future__ import annotations

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

INTAKE_PATH = "/v1/audio/transcriptions"
# Boundaries, part headers and the small text fields (model, source, recorded_at, ...).
MULTIPART_OVERHEAD_ALLOWANCE_BYTES = 64 * 1024


class UploadSizeLimitMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] == "POST" and scope["path"] == INTAKE_PATH:
            # Read at request time: tests and operators may replace app.state.settings.
            max_upload_bytes = scope["app"].state.settings.max_upload_bytes
            declared = _declared_content_length(scope)
            if declared is not None and declared > max_upload_bytes + MULTIPART_OVERHEAD_ALLOWANCE_BYTES:
                response = JSONResponse(
                    status_code=413,
                    content={"detail": {"code": "upload_too_large", "message": f"The file exceeds {max_upload_bytes} bytes."}},
                    headers={"Connection": "close"},
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _declared_content_length(scope: Scope) -> int | None:
    for name, value in scope.get("headers", []):
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None
