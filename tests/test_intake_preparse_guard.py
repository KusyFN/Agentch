"""Intake pre-parse guard: bearer check before any body byte is read, and a real received-byte cap.

The app is driven in-process through its ASGI interface with benign, generated
multipart bodies; nothing touches the network.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import httpx
from conftest import Harness, standard_wav

from agentch.api.upload_limit import MULTIPART_OVERHEAD_ALLOWANCE_BYTES, request_byte_cap

CHUNK = 4096


def _multipart(audio: bytes) -> tuple[bytes, str]:
    request = httpx.Request(
        "POST", "http://agentch.test/", data={"model": "whisper-1"}, files={"file": ("a.wav", audio, "audio/wav")}
    )
    return request.read(), request.headers["content-type"]


class _Call:
    def __init__(self, status: int, body: bytes, headers: dict[str, str], bytes_pulled: int, receive_calls: int) -> None:
        self.status, self.body, self.headers = status, body, headers
        self.bytes_pulled, self.receive_calls = bytes_pulled, receive_calls

    def json(self) -> Any:
        import json

        return json.loads(self.body)


def _call(
    harness: Harness,
    body: bytes,
    content_type: str,
    *,
    token: str | None,
    content_length: bool = False,
    path: str = "/v1/audio/transcriptions",
    method: str = "POST",
) -> _Call:
    headers = [(b"content-type", content_type.encode())]
    if token is not None:
        headers.append((b"authorization", f"Bearer {token}".encode()))
    if content_length:
        headers.append((b"content-length", str(len(body)).encode()))
    else:
        headers.append((b"transfer-encoding", b"chunked"))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 1),
        "server": ("agentch.test", 80),
    }
    chunks = [body[i : i + CHUNK] for i in range(0, len(body), CHUNK)] or [b""]
    state = {"index": 0, "pulled": 0, "calls": 0}
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        state["calls"] += 1
        if state["index"] >= len(chunks):
            await asyncio.sleep(0)
            return {"type": "http.disconnect"}
        chunk = chunks[state["index"]]
        state["index"] += 1
        state["pulled"] += len(chunk)
        return {"type": "http.request", "body": chunk, "more_body": state["index"] < len(chunks)}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    asyncio.run(harness.client.app(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    response_body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    response_headers = {k.decode().lower(): v.decode() for k, v in start["headers"]}
    return _Call(start["status"], response_body, response_headers, state["pulled"], state["calls"])


def _incoming_empty(harness: Harness) -> bool:
    return not list((harness.settings.audio_dir / "incoming").iterdir())


def test_missing_token_is_rejected_before_any_body_byte_is_read(harness: Harness) -> None:
    body, content_type = _multipart(standard_wav(seed=70))

    result = _call(harness, body, content_type, token=None)

    assert result.status == 401
    assert result.json() == {"detail": {"code": "missing_token", "message": "Send 'Authorization: Bearer <token>'."}}
    assert result.headers["www-authenticate"] == "Bearer"
    assert result.receive_calls == 0 and result.bytes_pulled == 0
    assert _incoming_empty(harness)


def test_invalid_token_is_rejected_before_any_body_byte_is_read(harness: Harness) -> None:
    body, content_type = _multipart(standard_wav(seed=71))

    result = _call(harness, body, content_type, token="agentch_not-a-real-token")

    assert result.status == 401
    assert result.json()["detail"]["code"] == "invalid_token"
    assert result.receive_calls == 0


def test_wrong_scope_token_is_rejected_before_any_body_byte_is_read(harness: Harness) -> None:
    body, content_type = _multipart(standard_wav(seed=72))

    result = _call(harness, body, content_type, token=harness.tokens["read"])

    assert result.status == 403
    assert result.json()["detail"]["code"] == "insufficient_scope"
    assert result.receive_calls == 0


def test_unauthorized_check_precedes_declared_size_check(harness: Harness) -> None:
    harness.client.app.state.settings = replace(harness.settings, max_upload_bytes=1000)
    body, content_type = _multipart(standard_wav(seed=73))

    result = _call(harness, body, content_type, token=None, content_length=True)

    assert result.status == 401 and result.receive_calls == 0


def test_chunked_body_without_content_length_is_cut_off_at_configured_cap(harness: Harness) -> None:
    max_upload_bytes = 1000
    harness.client.app.state.settings = replace(harness.settings, max_upload_bytes=max_upload_bytes)
    body, content_type = _multipart(standard_wav(seed=74))
    cap = request_byte_cap(max_upload_bytes)
    assert len(body) > cap + 4 * CHUNK  # the generated body really is larger than the cap

    result = _call(harness, body, content_type, token=harness.tokens["ingest"])

    assert result.status == 413
    assert result.json()["detail"]["code"] == "upload_too_large"
    assert result.headers["connection"] == "close"
    # Reading stopped at the first chunk that crossed the cap.
    assert cap < result.bytes_pulled <= cap + CHUNK
    assert _incoming_empty(harness)


def test_over_limit_body_leaves_no_unclosed_upload_spools(harness: Harness, monkeypatch: Any) -> None:
    import starlette.formparsers as formparsers

    opened: list[Any] = []
    original = formparsers.SpooledTemporaryFile

    class TrackingSpool(original):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            opened.append(self)

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", TrackingSpool)
    harness.client.app.state.settings = replace(harness.settings, max_upload_bytes=1000)
    body, content_type = _multipart(standard_wav(seed=77))

    result = _call(harness, body, content_type, token=harness.tokens["ingest"])

    assert result.status == 413
    assert opened, "the file part should have started spooling before the cap was hit"
    assert all(spool.closed for spool in opened)


def test_guard_matches_router_path_under_root_path() -> None:
    from agentch.api.upload_limit import is_intake_request

    def scope(path: str, root_path: str) -> dict[str, Any]:
        return {"type": "http", "method": "POST", "path": path, "root_path": root_path}

    assert is_intake_request(scope("/v1/audio/transcriptions", ""))
    assert is_intake_request(scope("/agentch/v1/audio/transcriptions", "/agentch"))
    # root_path is stripped only at a segment boundary, like Starlette's router.
    assert is_intake_request(scope("/v1/audio/transcriptions", "/v"))
    assert not is_intake_request(scope("/v1/audio/transcriptions/", ""))


def test_chunked_body_within_cap_is_accepted(harness: Harness) -> None:
    body, content_type = _multipart(standard_wav(seed=75))

    result = _call(harness, body, content_type, token=harness.tokens["ingest"])

    assert result.status == 202, result.body
    assert result.bytes_pulled == len(body)


def test_cap_is_upload_limit_plus_documented_overhead() -> None:
    assert request_byte_cap(1000) == 1000 + MULTIPART_OVERHEAD_ALLOWANCE_BYTES == 1000 + 64 * 1024


def test_guard_applies_only_to_intake_route_and_method(harness: Harness) -> None:
    assert harness.client.get("/healthz").status_code == 200
    # Other routes keep their normal dependency-based auth responses.
    read = harness.client.get("/v1/admin/jobs")
    assert read.status_code == 401 and read.json()["detail"]["code"] == "missing_token"
    # Non-POST on the intake path is not intercepted by the guard (router answers 405).
    assert harness.client.get("/v1/audio/transcriptions").status_code == 405


def test_authorized_upload_and_idempotency_still_work_through_guard(harness: Harness) -> None:
    audio = standard_wav(seed=76)
    first = harness.upload(audio, idempotency_key="guard-1")
    second = harness.upload(audio, idempotency_key="guard-1")

    assert first.status_code == 202 and second.status_code == 202
    assert second.json()["agentch"]["recording_id"] == first.json()["agentch"]["recording_id"]
    assert second.json()["agentch"]["duplicate"] is True
