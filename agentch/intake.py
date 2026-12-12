"""Upload intake: staging, idempotency, retention anchoring and job creation.

Both the Auday candidate adapter and manual file intake use this path, so
idempotency and retention rules are identical for every source.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from agentch.auday_metadata import auday_filename_time_candidate
from agentch.config import Settings
from agentch.db import transaction
from agentch.storage import AudioStore
from agentch.textutil import clean_text
from agentch.timeutil import DAY_MS, parse_aware_timestamp, to_ms

SOURCES = ("auday", "manual")
ALLOWED_EXTENSIONS = frozenset(
    {".m4a", ".mp3", ".wav", ".flac", ".ogg", ".opus", ".webm", ".mp4", ".aac", ".caf", ".amr", ".3gp"}
)
IDEMPOTENCY_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._:\-]{1,200}$")
# Device clocks reset to 1970 or similar are not evidence of the real recording time.
_EARLIEST_PLAUSIBLE_RECORDING_MS = to_ms(datetime(2015, 1, 1, tzinfo=timezone.utc))
_COPY_BLOCK_BYTES = 1024 * 1024


class UploadTooLarge(Exception):
    pass


class EmptyUpload(Exception):
    pass


class IdempotencyConflict(Exception):
    """The Idempotency-Key was already used for different audio bytes."""


class RecordingAlreadyExpired(Exception):
    """The trusted recording time is so old that the audio retention window has already closed."""


@dataclass(frozen=True)
class StagedUpload:
    path: Path
    sha256: str
    byte_size: int


@dataclass(frozen=True)
class RecordedAtDecision:
    occurred_at_ms: int
    trusted: bool
    basis: str


@dataclass(frozen=True)
class IntakeRequest:
    source: str
    ingest_token_id: int
    idempotency_key: str | None
    client_recorded_at: str | None
    original_filename: str | None
    client_model: str | None
    client_recorded_end_at: str | None = None
    # Set ONLY by the authenticated native Auday async route after inspect_pcm_wav validated the
    # complete PCM WAV: (frames, sample_rate). Enables the opt-in filename clock candidate.
    native_auday_wav: tuple[int, int] | None = None


@dataclass(frozen=True)
class IntakeResult:
    recording_id: str
    job_id: str
    status: str
    duplicate: bool


def stage_upload(source: BinaryIO, store: AudioStore, max_bytes: int) -> StagedUpload:
    """Streams an upload into a private temp file while hashing it. Deletes the file on any failure."""
    path = store.new_incoming_path()
    digest = hashlib.sha256()
    size = 0
    file_descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(file_descriptor, "wb") as output:
            while block := source.read(_COPY_BLOCK_BYTES):
                size += len(block)
                if size > max_bytes:
                    raise UploadTooLarge(f"upload exceeds {max_bytes} bytes")
                digest.update(block)
                output.write(block)
        if size == 0:
            raise EmptyUpload("uploaded file is empty")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return StagedUpload(path=path, sha256=digest.hexdigest(), byte_size=size)


def decide_recorded_at(client_value: str | None, received_at_ms: int, max_future_skew_ms: int) -> RecordedAtDecision:
    """Uses the client's recording time only when it is explicit and plausible.

    The Auday payload schema is unverified, so a client timestamp is trusted only
    when it carries a UTC offset, is not in the future beyond clock skew and is
    not implausibly old. Otherwise the server receive time is used.
    """
    if not client_value:
        return RecordedAtDecision(received_at_ms, False, "not_provided")
    parsed = parse_aware_timestamp(client_value)
    if parsed is None:
        return RecordedAtDecision(received_at_ms, False, "unparseable_or_missing_utc_offset")
    recorded_ms = to_ms(parsed)
    if recorded_ms > received_at_ms + max_future_skew_ms:
        return RecordedAtDecision(received_at_ms, False, "in_future")
    if recorded_ms < _EARLIEST_PLAUSIBLE_RECORDING_MS:
        return RecordedAtDecision(received_at_ms, False, "implausibly_old")
    return RecordedAtDecision(recorded_ms, True, "client_recorded_at")


# recorded_at_basis of a start taken from the native Auday WAV basename (opt-in, no schema change).
AUDAY_FILENAME_BASIS = "auday_native_filename_utc"


def decide_auday_filename_start(
    basename: str | None,
    frames: int,
    sample_rate: int,
    received_at_ms: int,
    max_future_skew_ms: int,
    retention_days: int,
) -> RecordedAtDecision | None:
    """Trusted start from the exact observed native Auday WAV basename, or None (= unknown).

    Uses only auday_filename_time_candidate (exact basename, strict UTC). Rejected: no candidate,
    a non-positive or implausibly old start, a start whose retention window has already closed,
    a start in the future, or a start + exact frame duration (rounded up) later than receipt
    plus the clock-skew allowance. Integer arithmetic only.
    """
    if not basename or frames <= 0 or sample_rate <= 0:
        return None
    candidate = auday_filename_time_candidate(basename)
    if candidate is None:
        return None
    start_ms = to_ms(candidate)
    if start_ms <= 0 or start_ms < _EARLIEST_PLAUSIBLE_RECORDING_MS:
        return None
    if start_ms + retention_days * DAY_MS <= received_at_ms:
        return None
    latest_ms = received_at_ms + max_future_skew_ms
    if start_ms > received_at_ms:
        return None
    # start + frames/rate seconds > latest, compared exactly in units of 1/(1000*rate) s.
    if start_ms * sample_rate + frames * 1000 > latest_ms * sample_rate:
        return None
    return RecordedAtDecision(start_ms, True, AUDAY_FILENAME_BASIS)


# A source span longer than this is not a plausible single recording (all-day is 12-18 h).
MAX_SOURCE_SPAN_MS = 48 * 60 * 60 * 1000
# Sources whose explicit end is accepted. The Auday payload schema is unverified, so an Auday
# end is kept as raw provenance only and never drives time or retention.
END_TRUSTED_SOURCES = frozenset({"manual"})


@dataclass(frozen=True)
class RecordedEndDecision:
    end_ms: int | None  # set only when trusted
    basis: str | None  # None when no end was supplied


def decide_recorded_end(
    client_value: str | None, source: str, start: RecordedAtDecision, received_at_ms: int, max_future_skew_ms: int
) -> RecordedEndDecision:
    """Trusts an explicit source end only for a supported source, with a UTC offset, after a
    trusted start, within MAX_SOURCE_SPAN_MS and not later than receipt plus clock skew.

    The skew allowance only tolerates a device clock slightly ahead of the server; retention
    never anchors later than receipt (see retention_anchor). Receipt never stands in for the end.
    """
    if not client_value:
        return RecordedEndDecision(None, None)
    if source not in END_TRUSTED_SOURCES:
        return RecordedEndDecision(None, "not_supported_for_source")
    parsed = parse_aware_timestamp(client_value)
    if parsed is None:
        return RecordedEndDecision(None, "unparseable_or_missing_utc_offset")
    if not start.trusted:
        return RecordedEndDecision(None, "start_not_trusted")
    end_ms = to_ms(parsed)
    if end_ms > received_at_ms + max_future_skew_ms:
        return RecordedEndDecision(None, "in_future")
    if end_ms < _EARLIEST_PLAUSIBLE_RECORDING_MS:
        return RecordedEndDecision(None, "implausibly_old")
    if end_ms <= start.occurred_at_ms:
        return RecordedEndDecision(None, "not_after_start")
    if end_ms - start.occurred_at_ms > MAX_SOURCE_SPAN_MS:
        return RecordedEndDecision(None, "span_too_long")
    return RecordedEndDecision(end_ms, "client_recorded_end_at")


def retention_anchor(start: RecordedAtDecision, end: RecordedEndDecision, received_at_ms: int) -> tuple[int, str]:
    """(anchor instant, basis) for audio expiry. Never later than receipt, so the deadline is
    never later than receipt + retention days. A trusted end wins; without one the safe
    fallback is the trusted start, or receipt when the start is unknown or after receipt."""
    if end.end_ms is not None:
        if end.end_ms <= received_at_ms:
            return end.end_ms, "source_end"
        return received_at_ms, "source_end_capped_at_receipt"
    if start.trusted and start.occurred_at_ms <= received_at_ms:
        return start.occurred_at_ms, "source_start"
    return received_at_ms, "server_received_at_fallback"


def safe_extension(filename: str | None) -> str:
    if not filename:
        return ".bin"
    suffix = Path(filename.replace("\\", "/")).suffix.lower()
    return suffix if suffix in ALLOWED_EXTENSIONS else ".bin"


def safe_display_filename(filename: str | None) -> str | None:
    if not filename:
        return None
    basename = clean_text(filename.replace("\\", "/").rsplit("/", 1)[-1])
    return basename[:200] or None


def register_upload(
    conn: sqlite3.Connection,
    store: AudioStore,
    settings: Settings,
    staged: StagedUpload,
    request: IntakeRequest,
    now_ms: int,
) -> IntakeResult:
    """Registers a staged upload exactly once and queues its transcription job.

    Dedupe order: an Idempotency-Key match wins (and must carry identical bytes);
    otherwise identical bytes already stored are treated as the same recording.
    The staged file is always consumed: moved into storage or deleted.
    """
    try:
        skew_ms = settings.recorded_at_max_future_skew_seconds * 1000
        decision = decide_recorded_at(request.client_recorded_at, now_ms, skew_ms)
        # An explicit recorded_at (even an invalid one) is authoritative and is never rescued.
        if (
            settings.auday_native_filename_clock_enabled
            and request.source == "auday"
            and request.native_auday_wav is not None
            and request.client_recorded_at is None
        ):
            frames, rate = request.native_auday_wav
            filename_decision = decide_auday_filename_start(
                request.original_filename, frames, rate, now_ms, skew_ms, settings.audio_retention_days
            )
            if filename_decision is not None:
                decision = filename_decision
        end_decision = decide_recorded_end(request.client_recorded_end_at, request.source, decision, now_ms, skew_ms)
        # Retention runs from the trusted end (else start), never later than receipt.
        retention_anchor_ms, retention_basis = retention_anchor(decision, end_decision, now_ms)
        audio_expires_at_ms = retention_anchor_ms + settings.audio_retention_days * DAY_MS

        with transaction(conn):
            existing = _find_existing(conn, request.idempotency_key, staged.sha256)
            if existing is not None:
                return existing
            if audio_expires_at_ms <= now_ms:
                raise RecordingAlreadyExpired(
                    "the trusted recorded_at is older than the audio retention window"
                )
            recording_id = f"rec_{uuid.uuid4().hex}"
            job_id = f"job_{uuid.uuid4().hex}"
            relative_path = store.original_relpath(recording_id, safe_extension(request.original_filename))
            store.adopt_incoming(staged.path, relative_path)
            try:
                _insert_recording(
                    conn, settings, staged, request, decision, recording_id, job_id,
                    relative_path, now_ms, audio_expires_at_ms, end_decision, retention_basis,
                )
            except BaseException:
                store.delete_file(relative_path)
                raise
        return IntakeResult(recording_id=recording_id, job_id=job_id, status="queued", duplicate=False)
    finally:
        staged.path.unlink(missing_ok=True)


def _find_existing(conn: sqlite3.Connection, idempotency_key: str | None, content_sha256: str) -> IntakeResult | None:
    if idempotency_key is not None:
        row = _recording_with_job(conn, "r.idempotency_key = ?", idempotency_key)
        if row is not None:
            if row["content_sha256"] != content_sha256:
                raise IdempotencyConflict("Idempotency-Key was already used with different audio content")
            return _duplicate_result(row)
    row = _recording_with_job(conn, "r.content_sha256 = ?", content_sha256)
    return _duplicate_result(row) if row is not None else None


def _recording_with_job(conn: sqlite3.Connection, condition: str, value: str) -> sqlite3.Row | None:
    return conn.execute(
        f"""SELECT r.id AS recording_id, r.status, r.content_sha256, j.id AS job_id
            FROM recordings AS r JOIN jobs AS j ON j.recording_id = r.id
            WHERE {condition} ORDER BY r.received_at_ms LIMIT 1""",
        (value,),
    ).fetchone()


def _duplicate_result(row: sqlite3.Row) -> IntakeResult:
    return IntakeResult(recording_id=row["recording_id"], job_id=row["job_id"], status=row["status"], duplicate=True)


def _insert_recording(
    conn: sqlite3.Connection,
    settings: Settings,
    staged: StagedUpload,
    request: IntakeRequest,
    decision: RecordedAtDecision,
    recording_id: str,
    job_id: str,
    relative_path: str,
    now_ms: int,
    audio_expires_at_ms: int,
    end_decision: RecordedEndDecision,
    retention_basis: str,
) -> None:
    conn.execute(
        """INSERT INTO recordings (
               id, source, ingest_token_id, idempotency_key, content_sha256, byte_size, original_filename,
               client_model, client_recorded_at, recorded_at_trusted, recorded_at_basis, occurred_at_ms,
               received_at_ms, audio_expires_at_ms, status,
               client_recorded_end_at, recorded_end_basis, source_end_at_ms, retention_basis)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?)""",
        (
            recording_id, request.source, request.ingest_token_id, request.idempotency_key, staged.sha256,
            staged.byte_size, safe_display_filename(request.original_filename),
            clean_text(request.client_model)[:100] if request.client_model else None,
            clean_text(request.client_recorded_at)[:64] if request.client_recorded_at else None,
            int(decision.trusted), decision.basis, decision.occurred_at_ms, now_ms, audio_expires_at_ms,
            clean_text(request.client_recorded_end_at)[:64] if request.client_recorded_end_at else None,
            end_decision.basis, end_decision.end_ms, retention_basis,
        ),
    )
    conn.execute(
        """INSERT INTO audio_files (recording_id, kind, relative_path, byte_size, created_at_ms, expires_at_ms)
           VALUES (?, 'original', ?, ?, ?, ?)""",
        (recording_id, relative_path, staged.byte_size, now_ms, audio_expires_at_ms),
    )
    conn.execute(
        """INSERT INTO jobs (id, recording_id, status, max_attempts, next_attempt_at_ms, created_at_ms, updated_at_ms)
           VALUES (?, ?, 'queued', ?, ?, ?, ?)""",
        (job_id, recording_id, settings.max_job_attempts, now_ms, now_ms, now_ms),
    )
