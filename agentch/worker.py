"""Background worker: claims persistent jobs and turns uploads into searchable transcripts.

Job lifecycle (jobs.status):
    queued --claim--> running --success--> succeeded
                         |--retryable error, attempts left--> queued (next_attempt_at_ms = backoff)
                         |--permanent error or no attempts left--> failed
A provider error whose outcome is uncertain (the request may have been received
and billed) is non-retryable: the job fails and an admin decides whether to
requeue it with POST /v1/admin/jobs/{id}/retry.
A running job whose lease expired (worker crash) is claimed again.

Re-billing is avoided per chunk: a chunk's segments, its 'transcribed' status
and its usage event are written in one transaction, and retries skip chunks
that are already transcribed. Speaker labels and task candidates are written
together with the final status, so they are produced exactly once.
"""

from __future__ import annotations

import logging
import random
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from agentch.audio import (
    AudioDecodeError,
    AudioTooLongError,
    PcmAudio,
    chunk_offset_to_original_ms,
    detect_speech_regions,
    ensure_duration_within_limit,
    plan_chunks,
    write_wav_slice,
)
from agentch.config import Settings
from agentch.db import connect, transaction
from agentch.diarization import Diarizer, SegmentSpan, assign_stable_labels
from agentch.jobs import AUDIO_EXPIRED_REASON, mark_job_failed
from agentch.providers import ChunkContext, TranscriptionError, TranscriptionProvider, TranscriptionResult
from agentch.retention import purge_expired_audio
from agentch.storage import AudioStore
from agentch.task_extraction import DueReference, SegmentText, extract_task_candidates
from agentch.textutil import clean_text, normalize_for_search
from agentch.timeutil import Clock, to_ms, utc_now

logger = logging.getLogger(__name__)


class AudioDecoder(Protocol):
    def decode(self, path: Path) -> PcmAudio: ...


class PermanentJobError(Exception):
    """Retrying cannot fix this job (audio expired, file missing, ...)."""


@dataclass(frozen=True)
class ClaimedJob:
    id: str
    recording_id: str
    attempts: int  # including the attempt that is starting now
    max_attempts: int


@dataclass(frozen=True)
class ChunkRow:
    id: int
    chunk_index: int
    start_ms: int
    end_ms: int
    status: str
    relative_path: str


class Worker:
    def __init__(
        self,
        *,
        settings: Settings,
        store: AudioStore,
        decoder: AudioDecoder,
        provider: TranscriptionProvider,
        diarizer: Diarizer | None = None,
        clock: Clock = utc_now,
        random_fraction: Callable[[], float] = random.random,
    ) -> None:
        self._settings = settings
        self._store = store
        self._decoder = decoder
        self._provider = provider
        self._diarizer = diarizer
        self._clock = clock
        self._random_fraction = random_fraction
        self._conn = connect(settings.db_path)

    def close(self) -> None:
        self._conn.close()

    def run_once(self) -> bool:
        """Processes at most one ready job. Returns False when no job was ready."""
        job = self._claim_next_job()
        if job is None:
            return False
        logger.info("job %s attempt %d/%d started for recording %s", job.id, job.attempts, job.max_attempts, job.recording_id)
        try:
            self._process(job)
        except TranscriptionError as exc:
            if exc.retryable:
                self._retry_or_fail(job, str(exc))
            else:
                self._fail(job, str(exc))
        except (PermanentJobError, AudioDecodeError, AudioTooLongError) as exc:
            self._fail(job, str(exc))
        except Exception as exc:  # noqa: BLE001 - bounded retry for unexpected failures
            logger.exception("job %s failed unexpectedly", job.id)
            self._retry_or_fail(job, f"unexpected error ({type(exc).__name__})")
        return True

    def run_forever(self, stop: threading.Event) -> None:
        next_purge_ms = 0
        while not stop.is_set():
            now_ms = self._now_ms()
            if now_ms >= next_purge_ms:
                report = purge_expired_audio(self._conn, self._store, now_ms)
                if report.recordings_purged:
                    logger.info("retention purge removed audio of %d recordings", report.recordings_purged)
                next_purge_ms = now_ms + int(self._settings.purge_interval_seconds * 1000)
            if not self.run_once():
                stop.wait(self._settings.worker_poll_seconds)

    # --- claiming and state transitions -------------------------------------------------

    def _claim_next_job(self) -> ClaimedJob | None:
        now_ms = self._now_ms()
        with transaction(self._conn):
            while True:
                row = self._conn.execute(
                    """SELECT id, recording_id, attempts, max_attempts FROM jobs
                       WHERE (status = 'queued' AND next_attempt_at_ms <= :now)
                          OR (status = 'running' AND lease_expires_at_ms <= :now)
                       ORDER BY next_attempt_at_ms, created_at_ms LIMIT 1""",
                    {"now": now_ms},
                ).fetchone()
                if row is None:
                    return None
                if row["attempts"] >= row["max_attempts"]:
                    # The last allowed attempt was interrupted (lease expired); do not exceed the bound.
                    mark_job_failed(self._conn, row["id"], row["recording_id"], "attempt limit reached", now_ms)
                    continue
                self._conn.execute(
                    """UPDATE jobs SET status = 'running', attempts = attempts + 1,
                           lease_expires_at_ms = ?, updated_at_ms = ? WHERE id = ?""",
                    (now_ms + self._settings.job_lease_seconds * 1000, now_ms, row["id"]),
                )
                self._conn.execute(
                    "UPDATE recordings SET status = 'processing', failure_reason = NULL WHERE id = ?",
                    (row["recording_id"],),
                )
                return ClaimedJob(row["id"], row["recording_id"], row["attempts"] + 1, row["max_attempts"])

    def _renew_lease(self, job: ClaimedJob) -> None:
        now_ms = self._now_ms()
        with transaction(self._conn):
            self._conn.execute(
                "UPDATE jobs SET lease_expires_at_ms = ?, updated_at_ms = ? WHERE id = ? AND status = 'running'",
                (now_ms + self._settings.job_lease_seconds * 1000, now_ms, job.id),
            )

    def _retry_or_fail(self, job: ClaimedJob, reason: str) -> None:
        if job.attempts >= job.max_attempts:
            self._fail(job, f"{reason}; attempt limit reached")
            return
        exponential = self._settings.retry_base_seconds * (2 ** (job.attempts - 1))
        delay_seconds = min(exponential, self._settings.retry_max_seconds) * (0.5 + 0.5 * self._random_fraction())
        now_ms = self._now_ms()
        with transaction(self._conn):
            self._conn.execute(
                """UPDATE jobs SET status = 'queued', next_attempt_at_ms = ?, lease_expires_at_ms = NULL,
                       last_error = ?, updated_at_ms = ? WHERE id = ? AND status = 'running'""",
                (now_ms + int(delay_seconds * 1000), reason[:500], now_ms, job.id),
            )
            self._conn.execute("UPDATE recordings SET status = 'queued' WHERE id = ?", (job.recording_id,))
        logger.warning("job %s will retry in %.0fs: %s", job.id, delay_seconds, reason)

    def _fail(self, job: ClaimedJob, reason: str) -> None:
        with transaction(self._conn):
            mark_job_failed(self._conn, job.id, job.recording_id, reason, self._now_ms())
        logger.warning("job %s failed permanently: %s", job.id, reason)

    # --- processing ----------------------------------------------------------------------

    def _process(self, job: ClaimedJob) -> None:
        self._ensure_audio_retained(job.recording_id)
        chunks = self._load_chunks(job.recording_id)
        pcm: PcmAudio | None = None
        if not chunks:
            pcm = self._decoder.decode(self._original_path(job.recording_id))
            # Checked here as well as in FfmpegDecoder so every decoder is bounded,
            # and before chunk planning so an over-long recording is never billed.
            ensure_duration_within_limit(pcm, self._settings.max_audio_duration_seconds)
            chunks = self._create_chunks(job.recording_id, pcm)
        for chunk in chunks:
            if chunk.status == "transcribed":
                continue
            self._ensure_audio_retained(job.recording_id)
            self._transcribe_chunk(job, chunk)
            self._renew_lease(job)
        self._finalize(job, pcm)

    def _ensure_audio_retained(self, recording_id: str) -> None:
        row = self._conn.execute(
            "SELECT audio_expires_at_ms, audio_purged_at_ms FROM recordings WHERE id = ?", (recording_id,)
        ).fetchone()
        if row is None:
            raise PermanentJobError("recording no longer exists")
        if row["audio_purged_at_ms"] is not None or row["audio_expires_at_ms"] <= self._now_ms():
            raise PermanentJobError(AUDIO_EXPIRED_REASON)

    def _original_path(self, recording_id: str) -> Path:
        row = self._conn.execute(
            """SELECT relative_path FROM audio_files
               WHERE recording_id = ? AND kind = 'original' AND deleted_at_ms IS NULL""",
            (recording_id,),
        ).fetchone()
        if row is None:
            raise PermanentJobError("original audio is no longer stored")
        path = self._store.resolve(row["relative_path"])
        if not path.is_file():
            raise PermanentJobError("original audio file is missing from storage")
        return path

    def _load_chunks(self, recording_id: str) -> list[ChunkRow]:
        rows = self._conn.execute(
            """SELECT c.id, c.chunk_index, c.start_ms, c.end_ms, c.status, a.relative_path
               FROM chunks AS c JOIN audio_files AS a ON a.id = c.audio_file_id
               WHERE c.recording_id = ? ORDER BY c.chunk_index""",
            (recording_id,),
        ).fetchall()
        return [ChunkRow(**dict(row)) for row in rows]

    def _create_chunks(self, recording_id: str, pcm: PcmAudio) -> list[ChunkRow]:
        vad = detect_speech_regions(pcm, self._settings.vad)
        plans = plan_chunks(vad.regions, self._settings.vad.max_chunk_ms)
        # Files from an attempt that crashed before registering its rows are untracked; start clean.
        self._store.delete_chunk_dir(recording_id)
        written: list[tuple[int, int, int, str, int]] = []
        try:
            for plan in plans:
                relative_path = self._store.chunk_relpath(recording_id, plan.index)
                size = write_wav_slice(self._store.prepare_file(relative_path), pcm, plan.start_ms, plan.end_ms)
                written.append((plan.index, plan.start_ms, plan.end_ms, relative_path, size))
            now_ms = self._now_ms()
            with transaction(self._conn):
                if self._conn.execute("SELECT 1 FROM chunks WHERE recording_id = ?", (recording_id,)).fetchone():
                    # Another worker registered identical (deterministic) chunks meanwhile.
                    return self._load_chunks(recording_id)
                expires_at_ms = self._conn.execute(
                    "SELECT audio_expires_at_ms FROM recordings WHERE id = ?", (recording_id,)
                ).fetchone()["audio_expires_at_ms"]
                self._conn.execute(
                    "UPDATE recordings SET duration_ms = ?, speech_ms = ? WHERE id = ?",
                    (pcm.duration_ms, vad.speech_ms, recording_id),
                )
                for index, start_ms, end_ms, relative_path, size in written:
                    cursor = self._conn.execute(
                        """INSERT INTO audio_files (recording_id, kind, relative_path, byte_size, created_at_ms, expires_at_ms)
                           VALUES (?, 'chunk', ?, ?, ?, ?)""",
                        (recording_id, relative_path, size, now_ms, expires_at_ms),
                    )
                    self._conn.execute(
                        """INSERT INTO chunks (recording_id, chunk_index, start_ms, end_ms, audio_file_id, status)
                           VALUES (?, ?, ?, ?, ?, 'pending')""",
                        (recording_id, index, start_ms, end_ms, cursor.lastrowid),
                    )
        except BaseException:
            self._store.delete_chunk_dir(recording_id)
            raise
        logger.info(
            "recording %s: %d speech chunks, %d of %d ms kept (threshold %.1f dBFS)",
            recording_id, len(plans), vad.speech_ms, pcm.duration_ms, vad.threshold_dbfs,
        )
        return self._load_chunks(recording_id)

    def _transcribe_chunk(self, job: ClaimedJob, chunk: ChunkRow) -> None:
        path = self._store.resolve(chunk.relative_path)
        if not path.is_file():
            raise PermanentJobError(f"chunk {chunk.chunk_index} audio is missing from storage")
        request_bytes = path.stat().st_size
        context = ChunkContext(job.recording_id, chunk.chunk_index, chunk.end_ms - chunk.start_ms)
        try:
            result = self._provider.transcribe(path, context, self._settings.transcription_language)
        except TranscriptionError as exc:
            outcome = "retryable_error" if exc.retryable else "permanent_error"
            with transaction(self._conn):
                self._insert_usage(job.recording_id, chunk, outcome, request_bytes, None)
            raise
        now_ms = self._now_ms()
        with transaction(self._conn):
            updated = self._conn.execute(
                "UPDATE chunks SET status = 'transcribed', transcribed_at_ms = ? WHERE id = ? AND status = 'pending'",
                (now_ms, chunk.id),
            )
            if updated.rowcount == 0:
                return  # another worker stored this chunk already
            for start_ms, end_ms, text in _map_segments(result, chunk):
                self._conn.execute(
                    """INSERT INTO segments (recording_id, chunk_id, start_ms, end_ms, text, text_norm)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (job.recording_id, chunk.id, start_ms, end_ms, text, normalize_for_search(text)),
                )
            self._insert_usage(job.recording_id, chunk, "success", request_bytes, result)

    def _insert_usage(
        self, recording_id: str, chunk: ChunkRow, outcome: str, request_bytes: int, result: TranscriptionResult | None
    ) -> None:
        self._conn.execute(
            """INSERT INTO usage_events (recording_id, chunk_id, provider, model, audio_ms, request_bytes, outcome,
                   input_tokens, output_tokens, created_at_ms)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                recording_id, chunk.id, self._provider.name, self._provider.model, chunk.end_ms - chunk.start_ms,
                request_bytes, outcome,
                result.input_tokens if result else None, result.output_tokens if result else None,
                self._now_ms(),
            ),
        )

    def _finalize(self, job: ClaimedJob, pcm: PcmAudio | None) -> None:
        recording = self._conn.execute(
            "SELECT occurred_at_ms, recorded_at_trusted FROM recordings WHERE id = ?", (job.recording_id,)
        ).fetchone()
        segments = self._conn.execute(
            "SELECT id, start_ms, end_ms, text FROM segments WHERE recording_id = ? ORDER BY start_ms, id",
            (job.recording_id,),
        ).fetchall()
        labels, used_labels, diarization_status = self._diarize(job.recording_id, segments, pcm)
        drafts = extract_task_candidates(
            [SegmentText(row["id"], row["text"], label) for row, label in zip(segments, labels)],
            DueReference(recording["occurred_at_ms"], bool(recording["recorded_at_trusted"]), self._settings.tz),
        )
        now_ms = self._now_ms()
        with transaction(self._conn):
            status = self._conn.execute(
                "SELECT status FROM recordings WHERE id = ?", (job.recording_id,)
            ).fetchone()["status"]
            if status == "transcribed":
                return  # finalized by another worker; labels are immutable, so do not touch them
            for row, label in zip(segments, labels):
                if label is not None:
                    self._conn.execute("UPDATE segments SET speaker_label = ? WHERE id = ?", (label, row["id"]))
            for label in used_labels:
                self._conn.execute(
                    "INSERT OR IGNORE INTO recording_speakers (recording_id, label) VALUES (?, ?)",
                    (job.recording_id, label),
                )
            for draft in drafts:
                self._conn.execute(
                    """INSERT INTO task_candidates (recording_id, segment_id, text, kind, commitment, owner_label,
                           due_text, due_date, due_date_basis, created_at_ms)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        job.recording_id, draft.segment_id, draft.text, draft.kind, draft.commitment, draft.owner_label,
                        draft.due.text, draft.due.date.isoformat() if draft.due.date else None, draft.due.basis, now_ms,
                    ),
                )
            self._conn.execute(
                """UPDATE recordings SET status = 'transcribed', failure_reason = NULL, diarization_status = ?,
                       transcription_provider = ?, transcription_model = ?, transcribed_at_ms = ? WHERE id = ?""",
                (diarization_status, self._provider.name, self._provider.model, now_ms, job.recording_id),
            )
            self._conn.execute(
                """UPDATE jobs SET status = 'succeeded', lease_expires_at_ms = NULL, last_error = NULL,
                       updated_at_ms = ? WHERE id = ?""",
                (now_ms, job.id),
            )
        logger.info(
            "job %s succeeded: %d segments, %d task candidates, diarization %s",
            job.id, len(segments), len(drafts), diarization_status,
        )

    def _diarize(
        self, recording_id: str, segments: list[sqlite3.Row], pcm: PcmAudio | None
    ) -> tuple[list[str | None], list[str], str]:
        """Returns (label per segment, labels used, diarization_status). Failure leaves speakers unknown."""
        unknown: list[str | None] = [None] * len(segments)
        if self._diarizer is None or not segments:
            return unknown, [], "not_attempted"
        try:
            audio = pcm if pcm is not None else self._decoder.decode(self._original_path(recording_id))
            spans = [SegmentSpan(row["id"], row["start_ms"], row["end_ms"]) for row in segments]
            cluster_keys = list(self._diarizer.assign(audio, spans))
            if len(cluster_keys) != len(spans):
                raise ValueError("diarizer returned a different number of assignments than segments")
            labels, used = assign_stable_labels(cluster_keys)
        except Exception as exc:  # noqa: BLE001 - transcription stays valid without speakers
            logger.warning("diarization failed for recording %s (%s); speakers stay unknown", recording_id, type(exc).__name__)
            return unknown, [], "failed"
        return labels, used, "completed"

    def _now_ms(self) -> int:
        return to_ms(self._clock())


def _map_segments(result: TranscriptionResult, chunk: ChunkRow) -> list[tuple[int, int, str]]:
    mapped: list[tuple[int, int, str]] = []
    for segment in result.segments:
        text = clean_text(segment.text)
        if not text:
            continue
        start_ms = chunk_offset_to_original_ms(chunk.start_ms, chunk.end_ms, segment.start_ms)
        end_ms = max(start_ms, chunk_offset_to_original_ms(chunk.start_ms, chunk.end_ms, segment.end_ms))
        mapped.append((start_ms, end_ms, text))
    return mapped
