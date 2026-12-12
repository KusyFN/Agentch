"""Opt-in native Auday asynchronous mode: persist a PCM WAV, answer a small 202 receipt, then serve
status and result reads that never transcribe. See docs/auday-async.md.

Activation: the operator enabled it (``AGENTCH_AUDAY_ASYNC_ENABLED``) AND the request carries
``X-Auday-Async: 1`` AND ``response_format=verbose_json`` on the normal intake route. Everything else
(headerless verbose_json, json, text) keeps its previous behavior.

Capabilities and secrets:

* ``task_id``: 64 lowercase hex characters from ``secrets.token_hex(32)``. It is the status capability
  and the primary key of ``auday_async_tasks``. Status answers only state and progress numbers.
* ``result_token``: ``HMAC-SHA256(key, CONTEXT || task_id)`` as 64 lowercase hex characters. The key is a
  required server-side 32-byte secret (``AGENTCH_AUDAY_ASYNC_RESULT_KEY_FILE`` or ``..._KEY``), never
  stored in the database, so read access to the database alone does not yield any result token. Because it
  is derived, every API process with the same key returns the same token for the same task, also after a
  restart. HMAC output is pseudorandom and independent of the (random) task id to anyone without the key.
* The result additionally requires the bearer of the SAME active ingest token that created the task.

Nothing here calls a provider: status and result only read the database.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import math
import re
import secrets
import sqlite3
import threading
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentch.auday_sync import SyncError, render_verbose_json
from agentch.config import ConfigError
from agentch.db import read_snapshot, transaction

ASYNC_HEADER = "X-Auday-Async"
RESULT_TOKEN_HEADER = "X-Auday-Result-Token"
RESPONSE_FORMAT = "verbose_json"
TASK_ID_PATTERN = re.compile(r"^[0-9a-f]{64}$")
RESULT_TOKEN_PATTERN = TASK_ID_PATTERN
STATES = ("queued", "processing", "completed", "failed")
TERMINAL_STATES = frozenset({"completed", "failed"})
# Every async response (receipt, status, result, errors) must not be cached by a client or proxy.
NO_STORE_HEADERS = {"Cache-Control": "no-store", "Pragma": "no-cache"}
RECEIPT_MAX_BYTES = 4096
POLL_INTERVAL_SECONDS = 0.25
# Domain separation: a key reused elsewhere (it should not be) still never yields the same MAC.
_RESULT_TOKEN_CONTEXT = b"agentch/auday-async/result-token/v1\x00"
_KEY_FILE_MAX_BYTES = 4096
_WAV_READ_FRAMES = 65536

KEY_ENV = "AGENTCH_AUDAY_ASYNC_RESULT_KEY"
KEY_FILE_ENV = "AGENTCH_AUDAY_ASYNC_RESULT_KEY_FILE"
PREVIOUS_KEY_ENV = "AGENTCH_AUDAY_ASYNC_RESULT_PREVIOUS_KEY"
PREVIOUS_KEY_FILE_ENV = "AGENTCH_AUDAY_ASYNC_RESULT_PREVIOUS_KEY_FILE"


class AsyncError(SyncError):
    """Maps to an HTTP error; ``code`` is stable and messages never contain ids, tokens or text."""


# --- result-token key ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ResultKeys:
    """Current key (issues and verifies) and an optional previous key (verifies only, for rotation)."""

    current: bytes = field(repr=False)
    previous: bytes | None = field(default=None, repr=False)

    def derive(self, task_id: str) -> str:
        return _mac(self.current, task_id)

    def verify(self, task_id: str, presented: str) -> bool:
        """Constant-time comparison against every configured key (always computes all of them)."""
        candidates = [self.current] + ([self.previous] if self.previous is not None else [])
        matched = False
        for key in candidates:
            matched |= hmac.compare_digest(_mac(key, task_id).encode("ascii"), presented.encode("ascii", "replace"))
        return matched


def _mac(key: bytes, task_id: str) -> str:
    return hmac.new(key, _RESULT_TOKEN_CONTEXT + task_id.encode("ascii"), hashlib.sha256).hexdigest()


def load_result_keys(env: Mapping[str, str]) -> ResultKeys:
    """Reads the required key and the optional previous key. Messages name variables, never values/paths."""
    current = _read_key(env, KEY_ENV, KEY_FILE_ENV, required=True)
    assert current is not None
    previous = _read_key(env, PREVIOUS_KEY_ENV, PREVIOUS_KEY_FILE_ENV, required=False)
    if previous is not None and hmac.compare_digest(previous, current):
        raise ConfigError(f"{PREVIOUS_KEY_ENV} must differ from {KEY_ENV}")
    return ResultKeys(current=current, previous=previous)


def _read_key(env: Mapping[str, str], name: str, file_name: str, *, required: bool) -> bytes | None:
    path = env.get(file_name, "").strip()
    inline = env.get(name, "").strip()
    if path and inline:
        raise ConfigError(f"set only one of {name} and {file_name}")
    if path:
        try:
            with open(path, "rb") as handle:
                raw = handle.read(_KEY_FILE_MAX_BYTES + 1)
        except OSError as exc:
            raise ConfigError(f"{file_name} could not be read") from exc
        if len(raw) > _KEY_FILE_MAX_BYTES:
            raise ConfigError(f"{file_name} is too large for a 32-byte hex key")
        try:
            text = raw.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise ConfigError(f"{file_name} must contain 64 hexadecimal characters") from exc
        source = file_name
    elif inline:
        text, source = inline, name
    else:
        if required:
            raise ConfigError(
                f"{file_name} (preferred) or {name} is required when AGENTCH_AUDAY_ASYNC_ENABLED=true; "
                "generate one with: python -c \"import secrets; print(secrets.token_hex(32))\""
            )
        return None
    if not re.fullmatch(r"[0-9a-fA-F]{64}", text):
        raise ConfigError(f"{source} must contain exactly 64 hexadecimal characters (32 bytes)")
    key = bytes.fromhex(text)
    if len(set(key)) == 1:
        raise ConfigError(f"{source} must be random (a repeated single byte is refused)")
    return key


# --- per-process runtime -------------------------------------------------------------------------


class TokenBucket:
    """Thread-safe per-process token bucket (burst = 2 x rate, at least 1)."""

    def __init__(self, rate_per_second: float, monotonic: Callable[[], float]) -> None:
        self._rate = rate_per_second
        self._burst = max(1.0, 2.0 * rate_per_second)
        self._tokens = self._burst
        self._monotonic = monotonic
        self._last = monotonic()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            now = self._monotonic()
            self._tokens = min(self._burst, self._tokens + max(0.0, now - self._last) * self._rate)
            self._last = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False


@dataclass(frozen=True)
class AsyncRuntime:
    keys: ResultKeys = field(repr=False)
    wait_slots: threading.BoundedSemaphore
    limiter: TokenBucket
    sleep: Callable[[float], None]
    monotonic: Callable[[], float]


# --- PCM WAV intake check ------------------------------------------------------------------------


@dataclass(frozen=True)
class WavInfo:
    frames: int
    sample_rate: int
    channels: int
    sample_width: int

    @property
    def duration_seconds(self) -> float:
        """Exact frames / rate rounded to 1 ms (well within the 10 ms receipt tolerance)."""
        return round(self.frames / self.sample_rate, 3)


def inspect_pcm_wav(path: Path, max_seconds: int) -> WavInfo:
    """Complete, uncompressed PCM WAV (format tag 1) only; streams the data, never buffers the file.

    Bounds: 1-2 channels, 8-32 bit, 8-96 kHz, at least 1 ms and at most ``max_seconds``. The duration
    bound is checked from the header BEFORE reading the data, and the data is then read to the end in
    bounded blocks so a truncated file is refused.
    """
    try:
        with wave.open(str(path), "rb") as wav:
            channels, width, rate, frames = wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()
            if not (1 <= channels <= 2 and 1 <= width <= 4 and 8000 <= rate <= 96000):
                raise AsyncError(422, "invalid_async_audio", "Asynchronous mode requires a supported PCM WAV.")
            if frames * 1000 < rate:
                raise AsyncError(422, "invalid_async_audio", "The PCM WAV is shorter than 1 ms.")
            if frames > rate * max_seconds:
                raise AsyncError(
                    413, "audio_too_long_for_async",
                    f"Asynchronous mode accepts at most {max_seconds} seconds of audio.",
                )
            remaining = frames
            while remaining:
                count = min(remaining, _WAV_READ_FRAMES)
                if len(wav.readframes(count)) != count * channels * width:
                    raise AsyncError(422, "invalid_async_audio", "The PCM WAV data is truncated.")
                remaining -= count
    except (wave.Error, EOFError) as exc:
        raise AsyncError(422, "invalid_async_audio", "Asynchronous mode requires a complete PCM WAV.") from exc
    return WavInfo(frames=frames, sample_rate=rate, channels=channels, sample_width=width)


# --- tasks ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    task_id: str
    recording_id: str
    duplicate: bool


_UNAVAILABLE = ("async_result_unavailable",
                "This audio matches a recording that cannot be tracked asynchronously for this token.")


def ensure_task(
    conn: sqlite3.Connection, *, recording_id: str, token_id: int, wav: WavInfo, now_ms: int, ttl_ms: int,
) -> Task:
    """Returns the one task of this recording, creating it at most once (serialized by BEGIN IMMEDIATE).

    Fails closed (409, nothing disclosed) unless the recording was ingested by this active token with
    source ``auday``. A repeat by the owner returns the same task id; after expiry it is refused (410).
    """
    with transaction(conn):
        owner = conn.execute(
            """SELECT r.ingest_token_id, r.source FROM recordings AS r
               JOIN api_tokens AS t ON t.id = r.ingest_token_id
               WHERE r.id = ? AND t.revoked_at_ms IS NULL""",
            (recording_id,),
        ).fetchone()
        if owner is None or owner["ingest_token_id"] != token_id or owner["source"] != "auday":
            raise AsyncError(409, *_UNAVAILABLE)
        row = conn.execute(
            """SELECT task_id, ingest_token_id, wav_frames, wav_sample_rate, expires_at_ms
               FROM auday_async_tasks WHERE recording_id = ?""",
            (recording_id,),
        ).fetchone()
        if row is not None:
            if row["ingest_token_id"] != token_id:
                raise AsyncError(409, *_UNAVAILABLE)
            if (row["wav_frames"], row["wav_sample_rate"]) != (wav.frames, wav.sample_rate):
                raise AsyncError(409, "async_task_conflict", "A different task already exists for this audio.")
            if row["expires_at_ms"] <= now_ms:
                raise AsyncError(
                    410, "async_task_expired",
                    "The asynchronous task for this audio has expired; it is not processed again.",
                )
            return Task(task_id=row["task_id"], recording_id=recording_id, duplicate=True)
        task_id = secrets.token_hex(32)
        conn.execute(
            """INSERT INTO auday_async_tasks (task_id, recording_id, ingest_token_id, response_format,
                   wav_frames, wav_sample_rate, created_at_ms, expires_at_ms)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (task_id, recording_id, token_id, RESPONSE_FORMAT, wav.frames, wav.sample_rate, now_ms, now_ms + ttl_ms),
        )
    return Task(task_id=task_id, recording_id=recording_id, duplicate=False)


def receipt(task_id: str, keys: ResultKeys, wav: WavInfo) -> dict[str, Any]:
    return {
        "auday_async": 1,
        "task_id": task_id,
        "result_token": keys.derive(task_id),
        "duration_seconds": wav.duration_seconds,
    }


# --- status --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _TaskView:
    recording_id: str
    ingest_token_id: int
    state: str
    error: str | None
    processed_ms: int
    duration_ms_exact: float


def _load_task(conn: sqlite3.Connection, task_id: str, now_ms: int) -> _TaskView | None:
    """None for an unknown, expired or revoked-owner task (callers answer one uniform 404)."""
    with read_snapshot(conn):
        row = conn.execute(
            """SELECT t.recording_id, t.ingest_token_id, t.wav_frames, t.wav_sample_rate, t.expires_at_ms,
                      r.status AS recording_status, r.ingest_token_id AS recording_token_id, r.source,
                      j.status AS job_status, j.attempts, k.revoked_at_ms
               FROM auday_async_tasks AS t
               JOIN recordings AS r ON r.id = t.recording_id
               JOIN api_tokens AS k ON k.id = t.ingest_token_id
               LEFT JOIN jobs AS j ON j.recording_id = r.id
               WHERE t.task_id = ?""",
            (task_id,),
        ).fetchone()
        if row is None or row["expires_at_ms"] <= now_ms or row["revoked_at_ms"] is not None:
            return None
        if row["recording_token_id"] != row["ingest_token_id"] or row["source"] != "auday":
            return None
        erased = conn.execute(
            """SELECT EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = :id)
                      OR EXISTS (SELECT 1 FROM segment_erasures WHERE recording_id = :id)""",
            {"id": row["recording_id"]},
        ).fetchone()[0]
        chunks = conn.execute(
            "SELECT start_ms, end_ms, status FROM chunks WHERE recording_id = ? ORDER BY start_ms, chunk_index",
            (row["recording_id"],),
        ).fetchall()
    duration_exact = row["wav_frames"] * 1000 / row["wav_sample_rate"]
    recording_status, job_status = row["recording_status"], row["job_status"]
    if recording_status == "transcribed":
        processed = math.floor(duration_exact)
    else:
        processed = _transcribed_prefix_ms(chunks)
    if erased:
        state, error = "failed", "transcript_erased"
    elif recording_status == "transcribed":
        state, error = "completed", None
    elif recording_status == "failed" or job_status in (None, "failed"):
        state, error = "failed", "transcription_failed"
    elif recording_status == "processing" or job_status == "running" or (row["attempts"] or 0) > 0:
        state, error = "processing", None
    else:
        state, error = "queued", None
    return _TaskView(
        recording_id=row["recording_id"], ingest_token_id=row["ingest_token_id"], state=state, error=error,
        processed_ms=max(0, min(processed, math.floor(duration_exact))), duration_ms_exact=duration_exact,
    )


def _transcribed_prefix_ms(chunks: list[sqlite3.Row]) -> int:
    """Conservative progress: the source time before the first chunk not yet transcribed.

    Chunks exist only after the whole file was analyzed; each is a speech region on the source timeline.
    Everything before the first pending chunk is therefore analyzed and transcribed. When every chunk is
    done (but the recording is not yet marked transcribed) only the end of the last chunk is claimed.
    Chunk rows are never deleted or reset, so the value never decreases.
    """
    prefix = 0
    for chunk in chunks:
        if chunk["status"] != "transcribed":
            return max(prefix, chunk["start_ms"])
        prefix = max(prefix, chunk["end_ms"])
    return prefix


def _status_body(view: _TaskView) -> dict[str, Any]:
    body: dict[str, Any] = {
        "state": view.state,
        "processed_seconds": view.processed_ms / 1000,
        "duration_seconds": round(view.duration_ms_exact / 1000, 3),
    }
    if view.error is not None:
        body["error"] = view.error
    return body


def task_status(
    conn: sqlite3.Connection, runtime: AsyncRuntime, task_id: str, *, wait_seconds: float, now_ms: Callable[[], int],
) -> dict[str, Any] | None:
    """Status body, or None (-> 404). Optionally waits (bounded, short autocommit reads, no transaction
    held) until the state or progress changes. Without a free wait slot it answers at once."""
    view = _load_task(conn, task_id, now_ms())
    if view is None or wait_seconds <= 0 or view.state in TERMINAL_STATES:
        return None if view is None else _status_body(view)
    if not runtime.wait_slots.acquire(blocking=False):
        return _status_body(view)
    try:
        first = _status_body(view)
        deadline = runtime.monotonic() + wait_seconds
        while True:
            remaining = deadline - runtime.monotonic()
            if remaining <= 0:
                return first
            runtime.sleep(min(POLL_INTERVAL_SECONDS, remaining))
            current = _load_task(conn, task_id, now_ms())
            if current is None:
                return None
            body = _status_body(current)
            if body != first:
                return body
    finally:
        runtime.wait_slots.release()


# --- result --------------------------------------------------------------------------------------

_NOT_FOUND = AsyncError(404, "task_not_found", "No such task is available.")


def not_found() -> AsyncError:
    return AsyncError(_NOT_FOUND.status_code, _NOT_FOUND.code, _NOT_FOUND.message)


def task_result(
    conn: sqlite3.Connection, keys: ResultKeys, task_id: str, presented_token: str | None, *,
    token_id: int, now_ms: int,
) -> dict[str, Any]:
    """verbose_json of a completed task for its owner. Every identity failure is the same 404."""
    well_formed = presented_token is not None and RESULT_TOKEN_PATTERN.match(presented_token) is not None
    token_ok = keys.verify(task_id, presented_token if well_formed else "0" * 64)  # always computed
    view = _load_task(conn, task_id, now_ms)
    if view is None or not well_formed or not token_ok or view.ingest_token_id != token_id:
        raise not_found()
    if view.state == "failed":
        if view.error == "transcript_erased":
            raise AsyncError(410, "transcript_erased", "The transcript of this recording was erased.")
        raise AsyncError(502, "transcription_failed", "Transcription of this recording failed.")
    if view.state != "completed":
        raise AsyncError(409, "result_not_ready", "The task has not completed yet; poll its status.")
    try:
        return render_verbose_json(conn, view.recording_id, token_id=token_id)
    except SyncError as exc:
        if exc.code == "sync_result_unavailable":  # ownership changed since the check above
            raise not_found() from exc
        raise AsyncError(exc.status_code, exc.code, exc.message) from exc


# --- log redaction -------------------------------------------------------------------------------

_CAPABILITY_IN_TEXT = re.compile(r"(?i)(/jobs/)[0-9a-f]{64}")


def redact(text: str) -> str:
    return _CAPABILITY_IN_TEXT.sub(r"\1<redacted>", text)


class RedactAsyncCapabilities(logging.Filter):
    """Removes task ids from access-log request paths. Tokens are only ever sent in headers, which are
    not logged; this keeps the status capability (in the path) out of logs too."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact(a) if isinstance(a, str) else a for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: redact(v) if isinstance(v, str) else v for k, v in record.args.items()}
        return True


LOGGERS_TO_REDACT = ("uvicorn.access", "uvicorn.error")


def install_log_redaction() -> None:
    for name in LOGGERS_TO_REDACT:
        logger = logging.getLogger(name)
        if not any(isinstance(existing, RedactAsyncCapabilities) for existing in logger.filters):
            logger.addFilter(RedactAsyncCapabilities())
