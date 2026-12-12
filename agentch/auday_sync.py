"""Opt-in synchronous Auday compatibility: wait briefly for one accepted recording and render it
as OpenAI-style ``verbose_json``.

Scope and guarantees (see docs/auday-sync.md):

* Only used when the operator enabled it (``AGENTCH_AUDAY_SYNC_ENABLED``) AND the request asks for
  ``response_format=verbose_json`` on the normal intake route, so the pre-parse bearer/body guard
  and the ``ingest`` scope apply unchanged. No new token privilege exists.
* The upload goes through the ordinary intake (one persistent recording + one job). The API never
  transcribes; it only polls the database with short autocommit reads (no transaction is held
  while waiting) until the worker finishes, a bound is hit, or the wait times out.
* The result is returned only for the recording this request created or was deduplicated to, and
  only when that recording was ingested by the SAME ingest token with the same source. Dedupe is
  global (content hash / Idempotency-Key across tokens), so any provenance mismatch fails closed
  without returning another recording’s IDs, metadata or text.
* Segments are rendered exactly as stored: seconds relative to this uploaded source, validated
  against the worker-measured duration. Nothing is invented; silence yields empty text/segments.
"""

from __future__ import annotations

import sqlite3
import threading
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentch.db import read_snapshot

POLL_INTERVAL_SECONDS = 0.25


class SyncError(Exception):
    """Maps to an HTTP error; ``code`` is stable and messages never contain transcript text."""

    def __init__(self, status_code: int, code: str, message: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers


@dataclass(frozen=True)
class SyncWaiter:
    """Process-wide bound on concurrent synchronous waits plus injectable timing (for tests)."""

    slots: threading.BoundedSemaphore
    sleep: Callable[[float], None]
    monotonic: Callable[[], float]


def validate_sync_wav(path: Path, max_seconds: int) -> None:
    """This first sync mode accepts bounded PCM WAV, including Auday's observed probe."""
    try:
        with wave.open(str(path), "rb") as wav:
            channels, width, rate, frames = (
                wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes(),
            )
            if not (1 <= channels <= 2 and 1 <= width <= 4 and 8000 <= rate <= 96000 and frames * 1000 >= rate):
                raise SyncError(422, "invalid_sync_audio", "Synchronous mode requires a supported PCM WAV.")
            if frames > rate * max_seconds:
                raise SyncError(413, "audio_too_long_for_sync", "PCM WAV exceeds the synchronous duration limit.")
            remaining = frames
            while remaining:
                count = min(remaining, 8192)
                if len(wav.readframes(count)) != count * channels * width:
                    raise SyncError(422, "invalid_sync_audio", "PCM WAV data is truncated.")
                remaining -= count
    except (wave.Error, EOFError) as exc:
        raise SyncError(422, "invalid_sync_audio", "Synchronous mode requires a complete PCM WAV.") from exc


def check_provenance(conn: sqlite3.Connection, recording_id: str, token_id: int, source: str) -> None:
    """Fails closed unless the (possibly deduplicated) recording was ingested by this token and source."""
    row = conn.execute(
        """SELECT r.ingest_token_id, r.source
           FROM recordings AS r JOIN api_tokens AS t ON t.id = r.ingest_token_id
           WHERE r.id = ? AND t.revoked_at_ms IS NULL""", (recording_id,)
    ).fetchone()
    if row is None or row["ingest_token_id"] != token_id or row["source"] != source:
        raise SyncError(
            409,
            "sync_result_unavailable",
            "This audio matches a recording that cannot be returned synchronously to this token.",
        )


def wait_for_result(
    conn: sqlite3.Connection,
    waiter: SyncWaiter,
    recording_id: str,
    *,
    token_id: int,
    wait_seconds: float,
    max_audio_ms: int,
) -> dict[str, Any]:
    deadline = waiter.monotonic() + wait_seconds
    while True:
        state = conn.execute(
            """SELECT r.status, r.duration_ms, j.status AS job_status
               FROM recordings AS r JOIN jobs AS j ON j.recording_id = r.id WHERE r.id = ?""",
            (recording_id,),
        ).fetchone()
        if state is None:
            raise SyncError(500, "sync_state_missing", "The accepted recording could not be found.")
        duration_ms = state["duration_ms"]
        if duration_ms is not None and duration_ms > max_audio_ms:
            raise SyncError(
                413,
                "audio_too_long_for_sync",
                f"Synchronous mode accepts at most {max_audio_ms // 1000} seconds of audio.",
            )
        if state["status"] == "failed" or state["job_status"] == "failed":
            raise SyncError(502, "transcription_failed", "Transcription of this recording failed.")
        if state["status"] == "transcribed":
            return render_verbose_json(conn, recording_id, token_id=token_id)
        remaining = deadline - waiter.monotonic()
        if remaining <= 0:
            raise SyncError(
                504,
                "sync_timeout",
                "Transcription did not finish within the synchronous wait limit.",
            )
        waiter.sleep(min(POLL_INTERVAL_SECONDS, remaining))


def render_verbose_json(conn: sqlite3.Connection, recording_id: str, *, token_id: int) -> dict[str, Any]:
    """Validated {text, segments:[{start, end, text}]} in seconds relative to this source.

    Speakers are omitted on purpose. Any timing that does not fit the measured duration, or a
    transcript an admin erased (fully or per segment), fails closed instead of being repaired.
    """
    with read_snapshot(conn):
        check_provenance(conn, recording_id, token_id, "auday")
        recording = conn.execute(
            "SELECT duration_ms FROM recordings WHERE id = ?", (recording_id,)
        ).fetchone()
        erased = conn.execute(
            """SELECT EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = :id)
                      OR EXISTS (SELECT 1 FROM segment_erasures WHERE recording_id = :id)""",
            {"id": recording_id},
        ).fetchone()[0]
        rows = conn.execute(
            "SELECT start_ms, end_ms, text FROM segments WHERE recording_id = ? ORDER BY start_ms, id",
            (recording_id,),
        ).fetchall()
    if erased:
        raise SyncError(410, "transcript_erased", "The transcript of this recording was erased.")
    duration_ms = recording["duration_ms"] if recording is not None else None
    if duration_ms is None or duration_ms <= 0:
        raise SyncError(502, "duration_unavailable", "The measured audio duration is unavailable.")
    return build_verbose_json([(r["start_ms"], r["end_ms"], r["text"]) for r in rows], duration_ms)


def build_verbose_json(segments: list[tuple[int, int, str]], duration_ms: int) -> dict[str, Any]:
    """Pure renderer: millisecond offsets on the source timeline -> seconds. Raises on bad data."""
    rendered: list[dict[str, Any]] = []
    for start_ms, end_ms, raw_text in segments:
        text = (raw_text or "").strip()
        if not text:
            continue  # nothing was said here; never emit an empty timed segment
        if not (
            isinstance(start_ms, int) and isinstance(end_ms, int) and 0 <= start_ms < end_ms <= duration_ms
        ):
            raise SyncError(502, "invalid_transcript_timing", "Stored segment timing is outside the audio.")
        rendered.append({"start": start_ms / 1000, "end": end_ms / 1000, "text": text})
    return {"text": " ".join(segment["text"] for segment in rendered), "segments": rendered}
