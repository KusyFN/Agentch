"""Lease ownership: a replaced (stale) worker must not change a job the current owner handles.

Each test pauses the stale worker inside an external call (decode or provider
request), lets the frozen clock pass the lease, runs a second worker, then lets
the stale worker continue.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest
from conftest import Harness, WaveDecoder, standard_wav

from agentch.audio import AudioDecodeError, PcmAudio
from agentch.config import ConfigError, Settings
from agentch.db import SCHEMA_VERSION, connect, init_db
from agentch.jobs import INFLIGHT_UNCERTAIN_REASON
from agentch.providers import (
    ChunkContext,
    FakeTranscriptionProvider,
    TranscriptionError,
    TranscriptionResult,
    TranscriptSegment,
)


class PausingDecoder(WaveDecoder):
    """Runs `during_decode` inside the decode, then finishes with `outcome` (None returns the audio)."""

    def __init__(self, during_decode: Callable[[], None], outcome: Exception | None = None) -> None:
        self._during_decode = during_decode
        self._outcome = outcome

    def decode(self, path: Path) -> PcmAudio:
        pcm = super().decode(path)
        self._during_decode()
        if self._outcome is not None:
            raise self._outcome
        return pcm


def _lease_passes(harness: Harness) -> None:
    harness.clock.advance(seconds=harness.settings.job_lease_seconds + 1)


def _replace_stale_worker_with_successful_one(harness: Harness) -> FakeTranscriptionProvider:
    _lease_passes(harness)
    provider = FakeTranscriptionProvider()
    assert harness.drain(harness.make_worker(provider)) == 1
    return provider


def _segment_count(harness: Harness, recording_id: str) -> int:
    return len(harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"])


@pytest.mark.parametrize(
    "stale_outcome",
    [
        RuntimeError("stale worker crashed late"),  # would requeue the job (retry path)
        AudioDecodeError("stale worker hit a decode error"),  # would fail the job (permanent path)
        None,  # would continue and register chunks (success path)
    ],
    ids=["retry", "fail", "continue"],
)
def test_stale_worker_cannot_change_a_job_the_current_worker_completed(
    harness: Harness, stale_outcome: Exception | None
) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=40))
    stale_provider = FakeTranscriptionProvider()
    stale = harness.make_worker(
        stale_provider,
        decoder=PausingDecoder(lambda: _replace_stale_worker_with_successful_one(harness), stale_outcome),
    )

    assert stale.run_once() is True

    job = harness.job_for(recording_id)
    assert job["status"] == "succeeded" and job["last_error"] is None
    assert harness.get(f"/v1/recordings/{recording_id}").json()["status"] == "transcribed"
    assert _segment_count(harness, recording_id) == 2
    assert stale_provider.calls == []


def test_worker_lost_during_a_provider_call_is_not_resent_automatically(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=41))
    replacement_provider = FakeTranscriptionProvider()

    def first_call_outlives_lease(context: ChunkContext) -> TranscriptionResult:
        _lease_passes(harness)
        assert harness.make_worker(replacement_provider).run_once() is False  # job failed for review, not claimed
        return TranscriptionResult(segments=(TranscriptSegment(0, context.duration_ms, "遅れて届いた結果"),))

    stale = harness.make_worker(FakeTranscriptionProvider(script=first_call_outlives_lease))
    assert stale.run_once() is True

    job = harness.job_for(recording_id)
    assert job["status"] == "failed" and job["last_error"] == INFLIGHT_UNCERTAIN_REASON
    assert harness.get(f"/v1/recordings/{recording_id}").json()["status"] == "failed"
    assert replacement_provider.calls == []
    assert _segment_count(harness, recording_id) == 0  # the stale result was not stored

    retry = harness.client.post(f"/v1/admin/jobs/{job['job_id']}/retry", headers=harness.auth("admin"))
    assert retry.status_code == 200
    harness.drain(harness.make_worker())
    assert harness.job_for(recording_id)["status"] == "succeeded"


def test_unexpected_provider_exception_needs_admin_review_instead_of_retry(harness: Harness) -> None:
    def connection_reset_mid_request(context: ChunkContext) -> TranscriptionResult:
        raise ConnectionResetError("reset after the upload started")

    provider = FakeTranscriptionProvider(script=connection_reset_mid_request)
    recording_id = harness.upload_ok(standard_wav(seed=42))

    harness.make_worker(provider).run_once()
    harness.clock.advance(seconds=3600)
    harness.make_worker(provider).run_once()

    job = harness.job_for(recording_id)
    assert job["status"] == "failed" and job["attempts"] == 1
    assert INFLIGHT_UNCERTAIN_REASON in job["last_error"]
    assert len(provider.calls) == 1


def test_retryable_provider_error_from_the_current_worker_is_still_requeued(harness: Harness) -> None:
    def unavailable(context: ChunkContext) -> TranscriptionResult:
        raise TranscriptionError("provider returned HTTP 503 (server_error)", retryable=True)

    recording_id = harness.upload_ok(standard_wav(seed=43))
    harness.make_worker(FakeTranscriptionProvider(script=unavailable)).run_once()

    assert harness.job_for(recording_id)["status"] == "queued"
    assert harness.get(f"/v1/recordings/{recording_id}").json()["status"] == "queued"


def test_admin_cannot_retry_a_succeeded_job(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=44))
    harness.drain(harness.make_worker())
    job_id = harness.job_for(recording_id)["job_id"]

    response = harness.client.post(f"/v1/admin/jobs/{job_id}/retry", headers=harness.auth("admin"))

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "job_not_failed"


def test_admin_cannot_retry_a_failed_job_whose_recording_is_transcribed(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=45))
    harness.drain(harness.make_worker())
    job_id = harness.job_for(recording_id)["job_id"]
    # State a stale worker could leave before ownership fencing existed.
    conn = connect(harness.settings.db_path)
    try:
        conn.execute("UPDATE jobs SET status = 'failed' WHERE id = ?", (job_id,))
    finally:
        conn.close()

    response = harness.client.post(f"/v1/admin/jobs/{job_id}/retry", headers=harness.auth("admin"))

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "recording_already_transcribed"
    assert harness.job_for(recording_id)["status"] == "failed"


def test_lease_must_cover_the_longest_external_call(tmp_path: Path) -> None:
    Settings(data_dir=tmp_path)  # defaults are consistent
    with pytest.raises(ConfigError, match="AGENTCH_JOB_LEASE_SECONDS"):
        Settings(data_dir=tmp_path, job_lease_seconds=900, ffmpeg_timeout_seconds=900)
    with pytest.raises(ConfigError, match="AGENTCH_JOB_LEASE_SECONDS"):
        Settings(data_dir=tmp_path, job_lease_seconds=1200, openai_timeout_seconds=1100)


def test_version_1_database_gains_lease_columns(tmp_path: Path) -> None:
    db_path = tmp_path / "agentch.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """CREATE TABLE schema_meta (version INTEGER NOT NULL);
           INSERT INTO schema_meta VALUES (1);
           CREATE TABLE jobs (id TEXT PRIMARY KEY, recording_id TEXT NOT NULL UNIQUE, status TEXT NOT NULL,
               attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL,
               next_attempt_at_ms INTEGER NOT NULL, lease_expires_at_ms INTEGER, last_error TEXT,
               created_at_ms INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL);"""
    )
    conn.close()

    init_db(db_path)

    conn = sqlite3.connect(db_path)
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
        assert {"lease_generation", "inflight_chunk_id"} <= columns
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION
    finally:
        conn.close()
