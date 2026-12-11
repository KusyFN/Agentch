"""Idempotent intake, persistent jobs, bounded retries and usage metering."""

from __future__ import annotations

from dataclasses import replace

from conftest import Harness, standard_wav

from agentch.db import connect
from agentch.providers import ChunkContext, FakeTranscriptionProvider, TranscriptionError, TranscriptionResult, TranscriptSegment


def _count(harness: Harness, table: str) -> int:
    conn = connect(harness.settings.db_path)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()


def test_same_idempotency_key_and_bytes_returns_the_same_recording(harness: Harness) -> None:
    audio = standard_wav()

    first = harness.upload(audio, idempotency_key="watch-0001")
    second = harness.upload(audio, idempotency_key="watch-0001")

    assert first.status_code == second.status_code == 202
    assert first.json()["agentch"]["duplicate"] is False
    assert second.json()["agentch"]["duplicate"] is True
    assert second.json()["agentch"]["recording_id"] == first.json()["agentch"]["recording_id"]
    assert second.json()["agentch"]["job_id"] == first.json()["agentch"]["job_id"]
    assert _count(harness, "recordings") == 1
    assert _count(harness, "jobs") == 1
    originals = list((harness.settings.audio_dir / "originals").iterdir())
    assert len(originals) == 1
    assert not list((harness.settings.audio_dir / "incoming").iterdir())


def test_reusing_an_idempotency_key_for_different_bytes_is_rejected(harness: Harness) -> None:
    harness.upload_ok(standard_wav(seed=1), idempotency_key="watch-0002")

    response = harness.upload(standard_wav(seed=2), idempotency_key="watch-0002")

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "idempotency_key_reused"
    assert _count(harness, "recordings") == 1
    assert not list((harness.settings.audio_dir / "incoming").iterdir())


def test_identical_bytes_without_key_are_deduplicated_by_content(harness: Harness) -> None:
    audio = standard_wav(seed=3)
    first_id = harness.upload_ok(audio)

    second = harness.upload(audio, source="manual")

    assert second.json()["agentch"]["recording_id"] == first_id
    assert second.json()["agentch"]["duplicate"] is True


def test_manual_intake_uses_the_same_api_and_rejects_unknown_sources(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=4), source="manual")
    assert harness.get(f"/v1/recordings/{recording_id}").json()["source"] == "manual"

    assert harness.upload(standard_wav(seed=5), source="dropbox").status_code == 422


def test_invalid_idempotency_key_and_empty_file_are_rejected(harness: Harness) -> None:
    assert harness.upload(standard_wav(seed=6), idempotency_key="bad key with spaces").status_code == 422
    assert harness.upload(b"").status_code == 422


def test_upload_over_size_limit_is_rejected_and_not_stored(harness: Harness) -> None:
    harness.client.app.state.settings = replace(harness.settings, max_upload_bytes=1000)

    response = harness.upload(standard_wav(seed=7))

    assert response.status_code == 413
    assert _count(harness, "recordings") == 0
    assert not list((harness.settings.audio_dir / "incoming").iterdir())


def test_job_survives_a_new_worker_instance(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=8))

    assert harness.job_for(recording_id)["status"] == "queued"  # persisted before any worker exists
    harness.drain(harness.make_worker())

    assert harness.job_for(recording_id)["status"] == "succeeded"
    assert harness.get(f"/v1/recordings/{recording_id}").json()["status"] == "transcribed"


def test_transient_failure_retries_with_backoff_without_rebilling_finished_chunks(harness: Harness) -> None:
    failures = {"remaining": 1}

    def script(context: ChunkContext) -> TranscriptionResult:
        if context.chunk_index == 1 and failures["remaining"]:
            failures["remaining"] -= 1
            raise TranscriptionError("provider returned HTTP 503 (server_error)", retryable=True)
        return TranscriptionResult(segments=(TranscriptSegment(0, context.duration_ms, f"区間{context.chunk_index}"),))

    provider = FakeTranscriptionProvider(script=script)
    worker = harness.make_worker(provider)
    recording_id = harness.upload_ok(standard_wav(seed=9))

    assert worker.run_once() is True
    job = harness.job_for(recording_id)
    assert job["status"] == "queued"
    assert job["attempts"] == 1
    assert "503" in job["last_error"]
    assert worker.run_once() is False  # backoff (10 s) has not elapsed

    harness.clock.advance(seconds=11)
    assert worker.run_once() is True

    assert harness.job_for(recording_id)["status"] == "succeeded"
    assert [call.chunk_index for call in provider.calls] == [0, 1, 1]
    usage = harness.get("/v1/admin/usage", scope="admin").json()
    assert usage["budget_cap_enforced"] is False
    (day,) = usage["days"]
    assert (day["calls"], day["succeeded"], day["retryable_errors"]) == (3, 2, 1)
    assert len(harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]) == 2


def test_retries_are_bounded_by_max_attempts(harness: Harness) -> None:
    def always_unavailable(context: ChunkContext) -> TranscriptionResult:
        raise TranscriptionError("provider returned HTTP 503 (server_error)", retryable=True)

    provider = FakeTranscriptionProvider(script=always_unavailable)
    worker = harness.make_worker(provider)
    recording_id = harness.upload_ok(standard_wav(seed=10))

    for _ in range(10):
        worker.run_once()
        harness.clock.advance(seconds=120)

    job = harness.job_for(recording_id)
    assert job["status"] == "failed"
    assert job["attempts"] == harness.settings.max_job_attempts
    assert len(provider.calls) == harness.settings.max_job_attempts
    assert harness.get(f"/v1/recordings/{recording_id}").json()["status"] == "failed"


def test_permanent_provider_error_fails_without_retry_and_admin_can_requeue(harness: Harness) -> None:
    def rejected(context: ChunkContext) -> TranscriptionResult:
        raise TranscriptionError("provider returned HTTP 400 (invalid_request_error)", retryable=False)

    worker = harness.make_worker(FakeTranscriptionProvider(script=rejected))
    recording_id = harness.upload_ok(standard_wav(seed=11))
    worker.run_once()
    job = harness.job_for(recording_id)
    assert job["status"] == "failed" and job["attempts"] == 1

    response = harness.client.post(f"/v1/admin/jobs/{job['job_id']}/retry", headers=harness.auth("admin"))
    assert response.status_code == 200
    harness.drain(harness.make_worker())
    assert harness.job_for(recording_id)["status"] == "succeeded"
