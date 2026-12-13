"""Background worker: claims persistent jobs and turns uploads into searchable transcripts.

Job lifecycle (jobs.status):
    queued --claim--> running --success--> succeeded
                         |--retryable error, attempts left--> queued (next_attempt_at_ms = backoff)
                         |--permanent error or no attempts left--> failed
A provider error whose outcome is uncertain (the request may have been received
and billed) is non-retryable: the job fails and an admin decides whether to
requeue it with POST /v1/admin/jobs/{id}/retry.
A running job whose lease expired (worker crash) is claimed again, unless the
lost worker may have had a provider request in flight (jobs.inflight_chunk_id
is set): that job fails for admin review instead of being resent.

Lease ownership: every claim increments jobs.lease_generation. Every write a
worker makes for its job (lease renewal, chunk results, retry, failure,
success) runs in a transaction that first updates the job row WHERE
status = 'running' AND lease_generation = <claimed generation>, and recording
or chunk rows are changed only after that update matched. A worker whose
update matches nothing has been replaced (or its job was failed by the purge or
requeued by an admin); it raises LeaseLostError, rolls back and stops without
further writes. This keeps a stale worker harmless even when an accidental
second worker runs next to the supported single worker.

Re-billing is avoided per chunk: a chunk's segments, its 'transcribed' status
and its usage event are written in one transaction, and retries skip chunks
that are already transcribed. Speaker labels and task candidates are written
together with the final status, so they are produced exactly once.
Chunk-local provider speakers (opt-in diarized OpenAI mode) belong to the chunk's
transaction instead, so they survive a restart exactly like the chunk's segments.
They never become recording-level speaker labels, task owners or names.

Streaming pass-1 checkpoint (agentch.analysis_checkpoint): written, reused-and-rejected and
deleted only through the same lease-fenced transactions; deleted together with chunk
registration and with every failure. It never changes when or how often a provider is called.

WAV block commitments (opt-in, AGENTCH_WAV_BLOCK_COMMITMENTS_ENABLED / Settings.wav_block_commitments_enabled,
default off; see
agentch.chunk_block_commitments): only the streaming path computes them, from the exact bytes pass 2 writes, with no
transaction held, and stores them in the chunk registration transaction after the ownership update. Either every
new chunk of the recording gets its commitments or none does; a capture or storage refusal leaves the chunks
unattested and transcription continues unchanged.
"""

from __future__ import annotations

import logging
import random
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from agentch.audio import (
    TARGET_SAMPLE_RATE,
    AudioDecodeError,
    AudioTooLongError,
    PcmAudio,
    chunk_offset_to_original_ms,
    detect_speech_regions,
    ensure_duration_within_limit,
    max_samples_for_duration,
    plan_chunks,
    write_wav_slice,
)
from agentch.analysis_checkpoint import (
    CheckpointRejected,
    SourceIdentity,
    analysis_fingerprint,
    current_source_identity,
    delete_checkpoint,
    file_sha256,
    insert_checkpoint,
    load_checkpoint_row,
    validate_checkpoint,
)
from agentch.chunk_block_commitments import ChunkCommitmentContext, insert_chunk_commitments
from agentch.streaming_chunks import (
    ChunkBudgetExceededError,
    DecodeMismatchError,
    InsufficientStorageError,
    PcmBlockSource,
    PlannedFile,
    StreamAnalysis,
    analyze_pcm_stream,
    plan_files,
    reserve_chunk_files,
    write_planned_chunks,
)
from agentch.wav_block_commitments import BlockCommitmentBuilder, BlockCommitmentError, BlockCommitments
from agentch.config import Settings
from agentch.db import CHUNK_SPEAKER_SOURCE_OPENAI, connect, transaction
from agentch.diarization import Diarizer, SegmentSpan, assign_stable_labels, new_speaker_id
from agentch.jobs import (
    AUDIO_EXPIRED_REASON,
    INFLIGHT_UNCERTAIN_REASON,
    SEGMENT_ERASURE_HOLD_REASON,
    mark_job_failed,
)
from agentch.providers import ChunkContext, TranscriptionError, TranscriptionProvider, TranscriptionResult
from agentch.recording_clock import CLOCK_COLUMNS
from agentch.retention import purge_expired_audio
from agentch.storage import AudioStore
from agentch.task_extraction import DueReference, SegmentText, extract_task_candidates
from agentch.textutil import clean_text, normalize_for_search
from agentch.timeutil import Clock, to_ms, utc_now

logger = logging.getLogger(__name__)

# One commitment capture per planned file of a streaming attempt, in plan order.
CommitmentCapture = list[tuple[ChunkCommitmentContext, BlockCommitmentBuilder]]
CapturedCommitments = list[tuple[ChunkCommitmentContext, BlockCommitments]]


class AudioDecoder(Protocol):
    def decode(self, path: Path) -> PcmAudio: ...


class PermanentJobError(Exception):
    """Retrying cannot fix this job (audio expired, file missing, ...)."""


class LeaseLostError(Exception):
    """This worker no longer owns the job. It must stop and write nothing more for it."""


_MAX_ERROR_LENGTH = 500
# Ownership condition for every worker write to its job row; see the module docstring.
_OWNED_BY_CLAIM = "id = :job_id AND status = 'running' AND lease_generation = :lease_generation"


@dataclass(frozen=True)
class ClaimedJob:
    id: str
    recording_id: str
    attempts: int  # including the attempt that is starting now
    max_attempts: int
    lease_generation: int  # fencing token: this worker owns the job only while the row still has it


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
        block_source: PcmBlockSource | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        diarization_decoder: AudioDecoder | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._decoder = decoder
        # When set (production), chunks are made by two bounded streaming passes; decoder.decode()
        # remains only for an optional diarizer. Without it, the in-memory path is used.
        self._block_source = block_source
        self._monotonic = monotonic
        if getattr(provider, "produces_chunk_speakers", False) and diarizer is not None:
            # Settings already reject this pair; checked here too so no wiring can let a local diarizer
            # and provider chunk speakers describe the same transcript.
            raise ValueError("a provider that returns chunk-local speakers cannot be combined with a local diarizer")
        self._provider = provider
        self._diarizer = diarizer
        # Whole-recording decode for the diarizer only; production caps it at the diarizer limit.
        self._diarization_decoder = diarization_decoder if diarization_decoder is not None else decoder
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
        except LeaseLostError:
            self._log_lease_lost(job)
        except TranscriptionError as exc:
            if exc.retryable:
                self._retry_or_fail(job, str(exc))
            else:
                self._fail(job, str(exc))
        except (PermanentJobError, AudioDecodeError, AudioTooLongError, ChunkBudgetExceededError) as exc:
            self._fail(job, str(exc))
        except InsufficientStorageError as exc:
            self._retry_or_fail(job, str(exc))
        except Exception as exc:  # noqa: BLE001 - bounded retry for unexpected failures
            logger.exception("job %s failed unexpectedly", job.id)
            self._retry_or_fail(job, f"unexpected error ({type(exc).__name__})")
        return True

    def run_forever(self, stop: threading.Event) -> None:
        # In "dedicated" mode `agentch retention` owns the periodic purge. The worker still refuses
        # expired or purged audio (_ensure_audio_retained, _register_chunks) and keeps its lease fences.
        worker_purges = self._settings.retention_mode == "worker"
        if not worker_purges:
            logger.info("periodic retention purge is delegated to the dedicated retention service")
        next_purge_ms = 0
        while not stop.is_set():
            now_ms = self._now_ms()
            if worker_purges and now_ms >= next_purge_ms:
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
                    """SELECT id, recording_id, attempts, max_attempts, lease_generation, inflight_chunk_id FROM jobs
                       WHERE (status = 'queued' AND next_attempt_at_ms <= :now)
                          OR (status = 'running' AND lease_expires_at_ms <= :now)
                       ORDER BY next_attempt_at_ms, created_at_ms LIMIT 1""",
                    {"now": now_ms},
                ).fetchone()
                if row is None:
                    return None
                if row["inflight_chunk_id"] is not None:
                    # The previous owner was lost after it may have sent a provider request.
                    # Resending could bill the chunk twice, so an admin decides instead.
                    mark_job_failed(self._conn, row["id"], row["recording_id"], INFLIGHT_UNCERTAIN_REASON, now_ms)
                    logger.warning("job %s needs admin review: %s", row["id"], INFLIGHT_UNCERTAIN_REASON)
                    continue
                if row["attempts"] >= row["max_attempts"]:
                    # The last allowed attempt was interrupted (lease expired); do not exceed the bound.
                    mark_job_failed(self._conn, row["id"], row["recording_id"], "attempt limit reached", now_ms)
                    continue
                if self._conn.execute(
                    "SELECT 1 FROM segment_erasures WHERE recording_id = ? LIMIT 1", (row["recording_id"],)
                ).fetchone() is not None:
                    # A segment of this recording was erased (e.g. a restored pre-transcription backup with
                    # an applied erasure manifest): transcribing it again could republish the erased text.
                    mark_job_failed(self._conn, row["id"], row["recording_id"], SEGMENT_ERASURE_HOLD_REASON, now_ms)
                    logger.warning("job %s held: %s", row["id"], SEGMENT_ERASURE_HOLD_REASON)
                    continue
                lease_generation = row["lease_generation"] + 1
                # Incrementing the generation fences out any previous owner that is still running.
                self._conn.execute(
                    """UPDATE jobs SET status = 'running', attempts = attempts + 1, lease_generation = ?,
                           lease_expires_at_ms = ?, updated_at_ms = ? WHERE id = ?""",
                    (lease_generation, now_ms + self._settings.job_lease_seconds * 1000, now_ms, row["id"]),
                )
                self._conn.execute(
                    "UPDATE recordings SET status = 'processing', failure_reason = NULL WHERE id = ?",
                    (row["recording_id"],),
                )
                return ClaimedJob(
                    row["id"], row["recording_id"], row["attempts"] + 1, row["max_attempts"], lease_generation
                )

    def _update_owned_job(self, job: ClaimedJob, assignments: str, **params: object) -> None:
        """Updates this worker's job row, or raises LeaseLostError if another claim replaced it.

        The caller must hold a transaction and must run this before changing any
        recording or chunk row, so the transaction rolls back when ownership is lost.
        """
        cursor = self._conn.execute(
            f"UPDATE jobs SET {assignments} WHERE {_OWNED_BY_CLAIM}",
            {**params, "job_id": job.id, "lease_generation": job.lease_generation},
        )
        if cursor.rowcount == 0:
            raise LeaseLostError(job.id)

    def _renew_lease(self, job: ClaimedJob) -> None:
        """Extends the lease by a full period. Called right before every long external call."""
        now_ms = self._now_ms()
        with transaction(self._conn):
            self._update_owned_job(
                job, "lease_expires_at_ms = :lease_until, updated_at_ms = :now",
                lease_until=now_ms + self._settings.job_lease_seconds * 1000, now=now_ms,
            )

    def _begin_provider_call(self, job: ClaimedJob, chunk: ChunkRow) -> None:
        """Renews the lease and records that a request for `chunk` may be in flight from now on."""
        now_ms = self._now_ms()
        with transaction(self._conn):
            self._update_owned_job(
                job, "lease_expires_at_ms = :lease_until, inflight_chunk_id = :chunk_id, updated_at_ms = :now",
                lease_until=now_ms + self._settings.job_lease_seconds * 1000, chunk_id=chunk.id, now=now_ms,
            )

    def _retry_or_fail(self, job: ClaimedJob, reason: str) -> None:
        if job.attempts >= job.max_attempts:
            self._fail(job, f"{reason}; attempt limit reached")
            return
        if self._has_inflight_call(job):
            self._fail(job, f"{reason}; {INFLIGHT_UNCERTAIN_REASON}")
            return
        exponential = self._settings.retry_base_seconds * (2 ** (job.attempts - 1))
        delay_seconds = min(exponential, self._settings.retry_max_seconds) * (0.5 + 0.5 * self._random_fraction())
        now_ms = self._now_ms()
        try:
            with transaction(self._conn):
                self._update_owned_job(
                    job,
                    """status = 'queued', next_attempt_at_ms = :next_attempt, lease_expires_at_ms = NULL,
                       last_error = :reason, updated_at_ms = :now""",
                    next_attempt=now_ms + int(delay_seconds * 1000), reason=reason[:_MAX_ERROR_LENGTH], now=now_ms,
                )
                self._conn.execute("UPDATE recordings SET status = 'queued' WHERE id = ?", (job.recording_id,))
        except LeaseLostError:
            self._log_lease_lost(job)
            return
        logger.warning("job %s will retry in %.0fs: %s", job.id, delay_seconds, reason)

    def _fail(self, job: ClaimedJob, reason: str) -> None:
        now_ms = self._now_ms()
        try:
            with transaction(self._conn):
                self._update_owned_job(
                    job, "status = 'failed', lease_expires_at_ms = NULL, last_error = :reason, updated_at_ms = :now",
                    reason=reason[:_MAX_ERROR_LENGTH], now=now_ms,
                )
                delete_checkpoint(self._conn, job.recording_id)  # a failed job keeps no pass-1 checkpoint
                self._conn.execute(
                    "UPDATE recordings SET status = 'failed', failure_reason = ? WHERE id = ? AND status != 'transcribed'",
                    (reason[:_MAX_ERROR_LENGTH], job.recording_id),
                )
        except LeaseLostError:
            self._log_lease_lost(job)
            return
        logger.warning("job %s failed permanently: %s", job.id, reason)

    def _has_inflight_call(self, job: ClaimedJob) -> bool:
        """True if a provider call raised something other than TranscriptionError, so its outcome is unknown.

        Only the owner sets or clears the marker, so reading it outside the
        retry transaction is safe; the retry update itself is still fenced.
        """
        row = self._conn.execute(
            f"SELECT inflight_chunk_id FROM jobs WHERE {_OWNED_BY_CLAIM}",
            {"job_id": job.id, "lease_generation": job.lease_generation},
        ).fetchone()
        return row is not None and row["inflight_chunk_id"] is not None

    def _log_lease_lost(self, job: ClaimedJob) -> None:
        logger.info(
            "job %s attempt %d no longer owns its lease (generation %d); stopped without further writes",
            job.id, job.attempts, job.lease_generation,
        )

    # --- processing ----------------------------------------------------------------------

    def _process(self, job: ClaimedJob) -> None:
        self._ensure_audio_retained(job.recording_id)
        chunks = self._load_chunks(job.recording_id)
        pcm: PcmAudio | None = None
        if not chunks and self._block_source is not None:
            chunks = self._create_chunks_streaming(job, self._original_path(job.recording_id))
        elif not chunks:
            self._renew_lease(job)  # the decode may run up to ffmpeg_timeout_seconds
            pcm = self._decoder.decode(self._original_path(job.recording_id))
            # Checked here as well as in FfmpegDecoder so every decoder is bounded,
            # and before chunk planning so an over-long recording is never billed.
            ensure_duration_within_limit(pcm, self._settings.max_audio_duration_seconds)
            chunks = self._create_chunks(job, pcm)
        for chunk in chunks:
            if chunk.status == "transcribed":
                continue
            self._ensure_audio_retained(job.recording_id)
            self._transcribe_chunk(job, chunk)
        self._renew_lease(job)  # diarization may decode the original again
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

    def _create_chunks(self, job: ClaimedJob, pcm: PcmAudio) -> list[ChunkRow]:
        recording_id = job.recording_id
        vad = detect_speech_regions(pcm, self._settings.vad)
        plans = plan_chunks(vad.regions, self._settings.vad.max_chunk_ms)
        # Confirm ownership right before touching the chunk directory, so a worker
        # replaced during the decode does not delete files of the current owner.
        self._renew_lease(job)
        # Files from an attempt that crashed before registering its rows are untracked; start clean.
        self._store.delete_chunk_dir(recording_id)
        written: list[tuple[int, int, int, str, int]] = []
        try:
            for plan in plans:
                relative_path = self._store.chunk_relpath(recording_id, plan.index)
                size = write_wav_slice(self._store.prepare_file(relative_path), pcm, plan.start_ms, plan.end_ms)
                written.append((plan.index, plan.start_ms, plan.end_ms, relative_path, size))
            registered = self._register_chunks(job, written, pcm.duration_ms, vad.speech_ms)
        except LeaseLostError:
            # The directory may already hold the new owner's files; leave it to that owner.
            raise
        except BaseException:
            self._store.delete_chunk_dir(recording_id)
            raise
        if registered:
            logger.info(
                "recording %s: %d speech chunks, %d of %d ms kept (threshold %.1f dBFS)",
                recording_id, len(plans), vad.speech_ms, pcm.duration_ms, vad.threshold_dbfs,
            )
        return self._load_chunks(recording_id)

    def _create_chunks_streaming(self, job: ClaimedJob, path: Path) -> list[ChunkRow]:
        """Two bounded decode passes: analyse (frame levels -> VAD -> plan), then write planned chunks only.

        Memory is one decoder block plus one level per VAD frame; the full PCM is never
        held in RAM or written to disk. Every limit is checked before the first chunk byte:
        duration (sample cap in both the decoder and the accumulator), chunk count,
        derived bytes, and free disk space (reserved per file). The lease is renewed
        before each pass and, throttled, while blocks arrive; each pass is also bounded
        by the decoder's idle and absolute timeouts.

        After a verified pass 1 whose plan fits the budgets, its small result is stored as a
        lease-fenced checkpoint. A later attempt for the same original, decoder and analysis
        configuration skips pass 1; pass 2 always runs from the start into a fresh generation
        directory, and a pass-2 decode mismatch deletes the checkpoint.
        """
        recording_id = job.recording_id
        assert self._block_source is not None
        max_samples = max_samples_for_duration(self._settings.max_audio_duration_seconds)
        heartbeat = self._lease_heartbeat(job)

        self._renew_lease(job)
        # Durable pass-1 boundary (agentch.analysis_checkpoint): only a completed, validated pass 1 of
        # the same original, decoder and analysis configuration is reused. Pass 2 always restarts at 0.
        fingerprints = self._checkpoint_fingerprints(max_samples)
        identity = self._checkpoint_identity(recording_id, path) if fingerprints is not None else None
        analysis: StreamAnalysis | None = None
        if fingerprints is not None and identity is not None:
            analysis = self._load_checkpoint(job, path, identity, fingerprints, max_samples)
        reused = analysis is not None
        if analysis is None:
            analysis = analyze_pcm_stream(
                self._block_source.open(path), self._settings.vad,
                max_samples=max_samples, sample_rate=TARGET_SAMPLE_RATE, progress=heartbeat,
            )
        vad = analysis.vad
        plans = plan_chunks(vad.regions, self._settings.vad.max_chunk_ms)
        files = plan_files(
            plans, sample_rate=analysis.sample_rate, total_samples=analysis.total_samples,
            max_chunks=self._settings.max_chunks_per_recording,
            max_derived_bytes=self._settings.max_derived_audio_bytes,
        )
        self._ensure_audio_retained(recording_id)  # pass 1 may have taken a while
        # Confirm ownership before touching storage. Files go only into this claim's own
        # generation directory, so a stale or newer worker can never delete or clobber them.
        self._renew_lease(job)
        # No checkpoint for an empty plan (no speech, no provider work): a resumed empty result would
        # register no chunks and so skip the pass-2 decode verification entirely.
        if fingerprints is not None and identity is not None and not reused and files:
            self._save_checkpoint(job, identity, fingerprints, analysis)
        generation = job.lease_generation
        self._cleanup_older_generations(job)
        written: list[tuple[int, int, int, str, int]] = []
        registered = False
        created_dir = False
        try:
            directory = self._store.create_generation_dir(recording_id, generation)
            created_dir = True
            relative_paths = [
                self._store.generation_chunk_relpath(recording_id, generation, item.plan.index) for item in files
            ]
            paths = [directory / relative_path.rsplit("/", 1)[1] for relative_path in relative_paths]
            reserve_chunk_files(paths, files, min_free_bytes=self._settings.min_free_disk_bytes)
            capture = self._start_commitment_capture(job, files, relative_paths) if files else None
            if files:
                try:
                    sizes = write_planned_chunks(
                        self._block_source.open(path), files, paths, analysis, progress=heartbeat,
                        pcm_sinks=None if capture is None else [builder for _, builder in capture],
                    )
                except DecodeMismatchError:
                    # The decode no longer reproduces the stored (or just computed) analysis: never
                    # reuse it. The retry reruns pass 1.
                    try:
                        self._clear_checkpoint(job)
                    except LeaseLostError:
                        pass  # the newer owner decides; the mismatch is reported below
                    raise
                written = [
                    (item.plan.index, item.plan.start_ms, item.plan.end_ms, relative_path, size)
                    for item, relative_path, size in zip(files, relative_paths, sizes, strict=True)
                ]
            # Hashing already happened during pass 2; this only collects the results, outside any transaction.
            commitments = self._finish_commitment_capture(job, capture)
            # Registered only after pass 2 reached a verified EOF (write_planned_chunks raises otherwise).
            registered = self._register_chunks(
                job, written, analysis.duration_ms, vad.speech_ms, recheck_retention=True, commitments=commitments
            )
        finally:
            if created_dir and (not registered or not written):
                # Includes LeaseLostError: only this generation's unreferenced files are removed.
                self._discard_generation(recording_id, generation)
        if registered:
            logger.info(
                "recording %s: %d speech chunks (%d bytes), %d of %d ms kept (threshold %.1f dBFS), streamed%s",
                recording_id, len(files), sum(item[4] for item in written), vad.speech_ms, analysis.duration_ms,
                vad.threshold_dbfs, " (pass 1 reused from checkpoint)" if reused else "",
            )
        return self._load_chunks(recording_id)

    # --- WAV block commitments (agentch.chunk_block_commitments, opt-in) -----------------------

    def _start_commitment_capture(
        self, job: ClaimedJob, files: list[PlannedFile], relative_paths: list[str]
    ) -> CommitmentCapture | None:
        """One builder per planned file, or None when the capture is off or cannot start (chunks stay unattested).

        The context holds no database ids: the file and chunk rows do not exist until registration.
        """
        if not self._settings.wav_block_commitments_enabled:
            return None
        try:
            capture: CommitmentCapture = []
            for item, relative_path in zip(files, relative_paths, strict=True):
                context = ChunkCommitmentContext(
                    recording_id=job.recording_id, lease_generation=job.lease_generation,
                    chunk_index=item.plan.index, start_ms=item.plan.start_ms, end_ms=item.plan.end_ms,
                    relative_path=relative_path,
                )
                if context.expected_samples != item.sample_count:
                    raise BlockCommitmentError("layout_mismatch", "planned chunk length differs from its offsets")
                builder = BlockCommitmentBuilder(expected_samples=item.sample_count, context=context.encode())
                capture.append((context, builder))
        except BlockCommitmentError as exc:
            self._log_commitments_skipped(job, exc.code)
            return None
        return capture

    def _finish_commitment_capture(
        self, job: ClaimedJob, capture: CommitmentCapture | None
    ) -> CapturedCommitments | None:
        """All chunks' commitments, or None if any one failed: never a partial set."""
        if capture is None:
            return None
        try:
            return [(context, builder.finish()) for context, builder in capture]
        except BlockCommitmentError as exc:
            self._log_commitments_skipped(job, exc.code)
            return None

    def _store_commitments(
        self, job: ClaimedJob, captured: CapturedCommitments, registered: list[tuple[int, int]], now_ms: int
    ) -> bool:
        """Inserts every chunk's commitments inside the caller's fenced registration transaction, all or none.

        ``registered`` holds (chunk id, audio file id) per written chunk, in the same order as ``captured``. A
        refusal (a context that does not name the chunk just inserted, or the guard trigger) rolls back only the
        commitment rows, through a savepoint, and returns False, so the chunks are still registered unattested.
        Other database errors propagate and roll back the whole registration.
        """
        self._conn.execute("SAVEPOINT chunk_block_commitments")
        try:
            if len(captured) != len(registered):
                raise BlockCommitmentError("layout_mismatch", "commitments do not cover exactly the written chunks")
            for (context, commitments), (chunk_id, audio_file_id) in zip(captured, registered, strict=True):
                if context.lease_generation != job.lease_generation or context.recording_id != job.recording_id:
                    raise BlockCommitmentError("layout_mismatch", "commitments belong to another claim")
                insert_chunk_commitments(
                    self._conn, chunk_id=chunk_id, audio_file_id=audio_file_id, context=context,
                    commitments=commitments, now_ms=now_ms,
                )
        except (BlockCommitmentError, sqlite3.IntegrityError) as exc:
            self._conn.execute("ROLLBACK TO chunk_block_commitments")
            self._conn.execute("RELEASE chunk_block_commitments")
            code = exc.code if isinstance(exc, BlockCommitmentError) else "refused_by_database"
            self._log_commitments_skipped(job, code)
            return False
        self._conn.execute("RELEASE chunk_block_commitments")
        return True

    @staticmethod
    def _log_commitments_skipped(job: ClaimedJob, code: str) -> None:
        # A fixed code only: never a digest, context, path or audio value.
        logger.warning(
            "recording %s: WAV block commitments not recorded (%s); its new chunks stay unattested",
            job.recording_id, code,
        )

    # --- pass-1 checkpoint (agentch.analysis_checkpoint) -------------------------------------

    def _checkpoint_fingerprints(self, max_samples: int) -> tuple[str, str] | None:
        """(decoder, analysis) fingerprints, or None when the block source cannot describe its decode."""
        fingerprint = getattr(self._block_source, "checkpoint_fingerprint", None)
        if not callable(fingerprint):
            return None
        decoder_fp = fingerprint()
        if not isinstance(decoder_fp, str) or not decoder_fp:
            return None
        return decoder_fp, analysis_fingerprint(
            self._settings.vad, sample_rate=TARGET_SAMPLE_RATE, max_samples=max_samples
        )

    def _checkpoint_identity(self, recording_id: str, path: Path) -> SourceIdentity | None:
        identity = current_source_identity(self._conn, recording_id)
        if identity is None or self._store.resolve(identity.relative_path) != path:
            return None
        return identity

    def _load_checkpoint(
        self, job: ClaimedJob, path: Path, identity: SourceIdentity, fingerprints: tuple[str, str], max_samples: int
    ) -> StreamAnalysis | None:
        """Returns a validated stored pass-1 result, or None (after deleting any rejected row)."""
        row = load_checkpoint_row(self._conn, job.recording_id)
        if row is None:
            return None
        try:
            analysis = validate_checkpoint(
                row, identity=identity, decoder_fingerprint=fingerprints[0], analysis_fp=fingerprints[1],
                lease_generation=job.lease_generation, sample_rate=TARGET_SAMPLE_RATE, max_samples=max_samples,
                max_regions=self._settings.max_chunks_per_recording, vad=self._settings.vad,
            )
            try:
                if path.stat().st_size != identity.byte_size:
                    raise CheckpointRejected("original_size")
                if file_sha256(path) != identity.content_sha256:
                    raise CheckpointRejected("original_content")
            except OSError:
                raise CheckpointRejected("original_unreadable") from None
        except CheckpointRejected as exc:
            logger.warning(
                "recording %s: discarded pass-1 checkpoint (%s); rerunning the analysis", job.recording_id, exc.reason
            )
            self._clear_checkpoint(job)
            return None
        logger.info(
            "recording %s: reusing completed pass-1 analysis of generation %d; pass 2 starts from the beginning",
            job.recording_id, row["lease_generation"],
        )
        return analysis

    def _save_checkpoint(
        self, job: ClaimedJob, identity: SourceIdentity, fingerprints: tuple[str, str], analysis: StreamAnalysis
    ) -> None:
        """Stores the verified pass-1 result in one fenced transaction, after a retention re-check."""
        recording_id = job.recording_id
        now_ms = self._now_ms()
        with transaction(self._conn):
            self._update_owned_job(job, "updated_at_ms = :now", now=now_ms)
            recording = self._conn.execute(
                "SELECT audio_expires_at_ms, audio_purged_at_ms FROM recordings WHERE id = ?", (recording_id,)
            ).fetchone()
            if recording is None:
                raise PermanentJobError("recording no longer exists")
            if recording["audio_purged_at_ms"] is not None or recording["audio_expires_at_ms"] <= now_ms:
                raise PermanentJobError(AUDIO_EXPIRED_REASON)
            if current_source_identity(self._conn, recording_id) != identity:
                return  # the stored original changed during pass 1; keep nothing
            blocked = self._conn.execute(
                """SELECT 1 WHERE EXISTS (SELECT 1 FROM chunks WHERE recording_id = :r)
                       OR EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = :r)
                       OR EXISTS (SELECT 1 FROM segment_erasures WHERE recording_id = :r)""",
                {"r": recording_id},
            ).fetchone()
            if blocked is not None:
                return
            insert_checkpoint(
                self._conn, recording_id, lease_generation=job.lease_generation, identity=identity,
                decoder_fingerprint=fingerprints[0], analysis_fp=fingerprints[1], analysis=analysis, now_ms=now_ms,
            )

    def _clear_checkpoint(self, job: ClaimedJob) -> None:
        """Deletes the recording's pass-1 checkpoint in a fenced transaction (LeaseLostError if replaced)."""
        with transaction(self._conn):
            self._update_owned_job(job, "updated_at_ms = :now", now=self._now_ms())
            delete_checkpoint(self._conn, job.recording_id)

    def _generation_referenced(self, recording_id: str, generation: int) -> bool:
        """True if any audio_files row (deleted or not) points into this generation directory."""
        prefix = self._store.generation_dir_relpath(recording_id, generation) + "/"
        row = self._conn.execute(
            "SELECT 1 FROM audio_files WHERE recording_id = ? AND substr(relative_path, 1, ?) = ? LIMIT 1",
            (recording_id, len(prefix), prefix),
        ).fetchone()
        return row is not None

    def _discard_generation(self, recording_id: str, generation: int) -> None:
        """Best-effort removal of one unregistered generation; never raises over the original error."""
        try:
            if self._generation_referenced(recording_id, generation):
                return  # adopted by a committed registration; owned by the DB now
            self._store.delete_generation_dir(recording_id, generation)
            self._store.rmdir_recording_dir_if_empty(recording_id)
        except Exception:  # noqa: BLE001 - leftovers are reclaimed by a later claim or the purge
            logger.warning("recording %s: could not remove chunk generation %d", recording_id, generation)

    def _cleanup_older_generations(self, job: ClaimedJob) -> None:
        """Removes directories of strictly older generations that no DB row references.

        Called while this worker holds the newest claim: an older generation's writer is fenced
        out and can never register, so its unreferenced files are garbage. Newer generations and
        anything that is not a generation-<int> directory are left alone.
        """
        try:
            generations = self._store.generation_numbers(job.recording_id)
        except Exception:  # noqa: BLE001
            logger.warning("recording %s: could not list chunk generations", job.recording_id)
            return
        for generation in generations:
            if generation >= job.lease_generation:
                continue
            try:
                if not self._generation_referenced(job.recording_id, generation):
                    self._store.delete_generation_dir(job.recording_id, generation)
            except Exception:  # noqa: BLE001
                logger.warning("recording %s: could not remove chunk generation %d", job.recording_id, generation)

    def _lease_heartbeat(self, job: ClaimedJob) -> Callable[[], None]:
        """Returns a progress callback that renews the lease at most every quarter lease (monotonic time).

        Renewal is a short fenced transaction; no transaction is held while decoding.
        LeaseLostError propagates out of the block loop, which kills and reaps ffmpeg.
        """
        interval = max(1.0, self._settings.job_lease_seconds / 4)
        last = self._monotonic()

        def beat() -> None:
            nonlocal last
            now = self._monotonic()
            if now - last >= interval:
                self._renew_lease(job)
                last = now

        return beat

    def _register_chunks(
        self, job: ClaimedJob, written: list[tuple[int, int, int, str, int]], duration_ms: int, speech_ms: int,
        *, recheck_retention: bool = False, commitments: CapturedCommitments | None = None,
    ) -> bool:
        """Registers written chunk files in one fenced transaction. False if another worker already had.

        With recheck_retention, expiry/purge is re-read inside the same owned transaction, so
        nothing is committed for a recording whose audio expired or was purged meanwhile
        (PermanentJobError, transaction rolled back).
        With commitments (streaming path, capture enabled), they are stored in this same transaction after the
        ownership update and the chunk rows, all or none (see _store_commitments).
        """
        recording_id = job.recording_id
        now_ms = self._now_ms()
        with transaction(self._conn):
            self._update_owned_job(job, "updated_at_ms = :now", now=now_ms)
            # Publishing chunks ends the pass-1 checkpoint's purpose; it goes in this same transaction.
            delete_checkpoint(self._conn, recording_id)
            if self._conn.execute("SELECT 1 FROM chunks WHERE recording_id = ?", (recording_id,)).fetchone():
                # Another worker registered identical (deterministic) chunks meanwhile.
                return False
            recording = self._conn.execute(
                "SELECT audio_expires_at_ms, audio_purged_at_ms FROM recordings WHERE id = ?", (recording_id,)
            ).fetchone()
            if recheck_retention:
                if recording is None:
                    raise PermanentJobError("recording no longer exists")
                if recording["audio_purged_at_ms"] is not None or recording["audio_expires_at_ms"] <= now_ms:
                    raise PermanentJobError(AUDIO_EXPIRED_REASON)
            expires_at_ms = recording["audio_expires_at_ms"]
            self._conn.execute(
                "UPDATE recordings SET duration_ms = ?, speech_ms = ? WHERE id = ?",
                (duration_ms, speech_ms, recording_id),
            )
            registered: list[tuple[int, int]] = []  # (chunk id, audio file id) per written chunk
            for index, start_ms, end_ms, relative_path, size in written:
                cursor = self._conn.execute(
                    """INSERT INTO audio_files (recording_id, kind, relative_path, byte_size, created_at_ms, expires_at_ms)
                       VALUES (?, 'chunk', ?, ?, ?, ?)""",
                    (recording_id, relative_path, size, now_ms, expires_at_ms),
                )
                audio_file_id = cursor.lastrowid
                cursor = self._conn.execute(
                    """INSERT INTO chunks (recording_id, chunk_index, start_ms, end_ms, audio_file_id, status)
                       VALUES (?, ?, ?, ?, ?, 'pending')""",
                    (recording_id, index, start_ms, end_ms, audio_file_id),
                )
                registered.append((cursor.lastrowid, audio_file_id))
            attested = commitments is not None and bool(written) and self._store_commitments(
                job, commitments, registered, now_ms
            )
        if attested:  # logged only after the commit
            logger.info("recording %s: WAV block commitments recorded for %d new chunks", recording_id, len(written))
        return True

    def _transcribe_chunk(self, job: ClaimedJob, chunk: ChunkRow) -> None:
        path = self._store.resolve(chunk.relative_path)
        if not path.is_file():
            raise PermanentJobError(f"chunk {chunk.chunk_index} audio is missing from storage")
        request_bytes = path.stat().st_size
        context = ChunkContext(job.recording_id, chunk.chunk_index, chunk.end_ms - chunk.start_ms)
        self._begin_provider_call(job, chunk)
        # From here until the marker is cleared, losing this worker leaves the job for admin review.
        # Any exception other than TranscriptionError keeps the marker set for the same reason.
        try:
            result = self._provider.transcribe(path, context, self._settings.transcription_language)
        except TranscriptionError as exc:
            outcome = "retryable_error" if exc.retryable else "permanent_error"
            with transaction(self._conn):
                self._update_owned_job(job, "inflight_chunk_id = NULL, updated_at_ms = :now", now=self._now_ms())
                self._insert_usage(job.recording_id, chunk, outcome, request_bytes, None)
            raise
        now_ms = self._now_ms()
        with transaction(self._conn):
            self._update_owned_job(job, "inflight_chunk_id = NULL, updated_at_ms = :now", now=now_ms)
            updated = self._conn.execute(
                "UPDATE chunks SET status = 'transcribed', transcribed_at_ms = ? WHERE id = ? AND status = 'pending'",
                (now_ms, chunk.id),
            )
            if updated.rowcount == 0:
                return  # another worker stored this chunk already
            for start_ms, end_ms, text, chunk_speaker in _map_segments(result, chunk):
                cursor = self._conn.execute(
                    """INSERT INTO segments (recording_id, chunk_id, start_ms, end_ms, text, text_norm)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (job.recording_id, chunk.id, start_ms, end_ms, text, normalize_for_search(text)),
                )
                if chunk_speaker is not None:
                    # Same transaction as the segment and the 'transcribed' status: a resumed job skips this
                    # chunk and keeps exactly these rows. segments.speaker_label stays NULL (see db.py).
                    self._conn.execute(
                        """INSERT INTO segment_chunk_speakers (segment_id, recording_id, chunk_id, ordinal, source)
                           VALUES (?, ?, ?, ?, ?)""",
                        (cursor.lastrowid, job.recording_id, chunk.id, chunk_speaker, CHUNK_SPEAKER_SOURCE_OPENAI),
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
        # Effective clock plus its revision. An admin correction committed after this read is
        # caught by the follow-up gate: the tasks are stamped with the revision read here.
        recording = self._conn.execute(
            f"SELECT {CLOCK_COLUMNS} FROM recordings AS r WHERE r.id = ?", (job.recording_id,)
        ).fetchone()
        segments = self._conn.execute(
            """SELECT s.id, s.start_ms, s.end_ms, s.text, c.start_ms AS chunk_start_ms, c.end_ms AS chunk_end_ms
               FROM segments AS s JOIN chunks AS c ON c.id = s.chunk_id
               WHERE s.recording_id = ? ORDER BY s.start_ms, s.id""",
            (job.recording_id,),
        ).fetchall()
        labels, used_labels, diarization_status = self._diarize(job, segments, pcm)
        drafts = extract_task_candidates(
            [
                SegmentText(row["id"], row["text"], label, row["chunk_start_ms"], row["chunk_end_ms"])
                for row, label in zip(segments, labels)
            ],
            DueReference(recording["occurred_at_ms"], bool(recording["recorded_at_trusted"]), self._settings.tz),
        )
        now_ms = self._now_ms()
        with transaction(self._conn):
            self._update_owned_job(
                job,
                """status = 'succeeded', lease_expires_at_ms = NULL, last_error = NULL, inflight_chunk_id = NULL,
                   updated_at_ms = :now""",
                now=now_ms,
            )
            status = self._conn.execute(
                "SELECT status FROM recordings WHERE id = ?", (job.recording_id,)
            ).fetchone()["status"]
            if status == "transcribed":
                return  # finalized earlier; labels are immutable, so do not touch them
            for row, label in zip(segments, labels):
                if label is not None:
                    self._conn.execute("UPDATE segments SET speaker_label = ? WHERE id = ?", (label, row["id"]))
            for label in used_labels:
                self._conn.execute(
                    "INSERT OR IGNORE INTO recording_speakers (recording_id, label, speaker_id) VALUES (?, ?, ?)",
                    (job.recording_id, label, new_speaker_id()),
                )
            for draft in drafts:
                self._conn.execute(
                    """INSERT INTO task_candidates (recording_id, segment_id, text, kind, commitment, owner_label,
                           due_text, due_date, due_date_basis, due_date_reference, created_at_ms, due_clock_revision)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        job.recording_id, draft.segment_id, draft.text, draft.kind, draft.commitment, draft.owner_label,
                        draft.due.text, draft.due.date.isoformat() if draft.due.date else None, draft.due.basis,
                        draft.due.reference, now_ms, recording["clock_revision"],
                    ),
                )
            self._conn.execute(
                """UPDATE recordings SET status = 'transcribed', failure_reason = NULL, diarization_status = ?,
                       transcription_provider = ?, transcription_model = ?, transcribed_at_ms = ? WHERE id = ?""",
                (diarization_status, self._provider.name, self._provider.model, now_ms, job.recording_id),
            )
        logger.info(
            "job %s succeeded: %d segments, %d task candidates, diarization %s",
            job.id, len(segments), len(drafts), diarization_status,
        )

    def _diarize(
        self, job: ClaimedJob, segments: list[sqlite3.Row], pcm: PcmAudio | None
    ) -> tuple[list[str | None], list[str], str]:
        """Returns (label per segment, labels used, diarization_status). Failure leaves speakers unknown.

        Runs after every chunk is transcribed, so a diarizer failure never re-runs the provider:
        it ends as 'failed' and the transcript is finalized without speakers. Only LeaseLostError
        propagates (another claim owns the job; this worker must write nothing more).

        A diarizer with max_audio_seconds is skipped ('not_attempted') when the recording's
        measured length (recordings.duration_ms, from pass 1) is unknown or longer, before
        any whole-recording decode. Decoded and in-memory PCM are checked against it again.
        """
        recording_id = job.recording_id
        unknown: list[str | None] = [None] * len(segments)
        if self._diarizer is None or not segments:
            return unknown, [], "not_attempted"
        limit_seconds = getattr(self._diarizer, "max_audio_seconds", None)
        limit_ms = None if limit_seconds is None else int(limit_seconds) * 1000
        if pcm is None and limit_ms is not None:
            measured = self._conn.execute(
                "SELECT duration_ms FROM recordings WHERE id = ?", (recording_id,)
            ).fetchone()
            duration_ms = None if measured is None else measured["duration_ms"]
            if duration_ms is None or duration_ms > limit_ms:
                logger.info(
                    "diarization skipped for recording %s: measured length unknown or above the %ss diarizer limit",
                    recording_id, limit_seconds,
                )
                return unknown, [], "not_attempted"
        if pcm is None:
            try:
                self._ensure_audio_retained(recording_id)  # never decode expired or purged audio
                path = self._original_path(recording_id)
            except PermanentJobError as exc:
                logger.warning("diarization not run for recording %s (%s); speakers stay unknown", recording_id, exc)
                return unknown, [], "failed"
            self._renew_lease(job)  # the decode may run up to the decoder timeout
            try:
                audio = self._diarization_decoder.decode(path)
            except Exception as exc:  # noqa: BLE001 - incl. AudioTooLongError from the capped decoder
                logger.warning(
                    "diarization decode failed for recording %s (%s); speakers stay unknown",
                    recording_id, type(exc).__name__,
                )
                return unknown, [], "failed"
        else:
            audio = pcm
        if limit_ms is not None and audio.duration_ms > limit_ms:
            logger.info("diarization skipped for recording %s: decoded audio above the diarizer limit", recording_id)
            return unknown, [], "not_attempted"
        self._renew_lease(job)  # a full lease for local inference
        try:
            spans = [SegmentSpan(row["id"], row["start_ms"], row["end_ms"]) for row in segments]
            cluster_keys = list(self._diarizer.assign(audio, spans))
            if len(cluster_keys) != len(spans):
                raise ValueError("diarizer returned a different number of assignments than segments")
            labels, used = assign_stable_labels(cluster_keys)
        except Exception as exc:  # noqa: BLE001 - transcription stays valid without speakers
            logger.warning("diarization failed for recording %s (%s); speakers stay unknown", recording_id, type(exc).__name__)
            return unknown, [], "failed"
        # Expiry guard: if inference outlived the lease and a newer claim took the job, stop here
        # (LeaseLostError) instead of finalizing with a stale claim.
        self._renew_lease(job)
        return labels, used, "completed"

    def _now_ms(self) -> int:
        return to_ms(self._clock())


def _map_segments(result: TranscriptionResult, chunk: ChunkRow) -> list[tuple[int, int, str, int | None]]:
    """(start_ms, end_ms, text, chunk-local speaker ordinal or None) on the original timeline."""
    mapped: list[tuple[int, int, str, int | None]] = []
    for segment in result.segments:
        text = clean_text(segment.text)
        if not text:
            continue
        start_ms = chunk_offset_to_original_ms(chunk.start_ms, chunk.end_ms, segment.start_ms)
        end_ms = max(start_ms, chunk_offset_to_original_ms(chunk.start_ms, chunk.end_ms, segment.end_ms))
        mapped.append((start_ms, end_ms, text, segment.chunk_speaker))
    return mapped
