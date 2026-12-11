"""Audio (original and derivatives) expires after the retention window; text and provenance stay."""

from __future__ import annotations

from datetime import timedelta

from conftest import Harness, standard_wav, texts_script

from agentch.providers import FakeTranscriptionProvider


def _purge(harness: Harness) -> dict:
    response = harness.client.post("/v1/admin/retention/purge", headers=harness.auth("admin"))
    assert response.status_code == 200
    return response.json()


def _audio_files(harness: Harness) -> list:
    root = harness.settings.audio_dir
    return [p for p in (root / "originals").rglob("*") if p.is_file()] + [
        p for p in (root / "chunks").rglob("*") if p.is_file()
    ]


def test_purge_removes_all_audio_at_expiry_but_search_and_provenance_remain(harness: Harness) -> None:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    recorded_at = (harness.clock() - timedelta(days=1)).isoformat()
    recording_id = harness.upload_ok(standard_wav(seed=20), recorded_at=recorded_at)
    texts[recording_id] = ["打ち合わせの議事録を残します", "予算は来月確定"]
    harness.drain(worker)
    assert len(_audio_files(harness)) == 3  # original + two speech chunks

    harness.clock.advance(days=8)  # 9 days after recording
    assert _purge(harness)["recordings_purged"] == 0
    assert len(_audio_files(harness)) == 3

    harness.clock.advance(days=1, seconds=1)  # 10 days + 1 s after recording
    report = _purge(harness)

    assert report == {"recordings_purged": 1, "files_deleted": 3, "stale_incoming_removed": 0}
    assert _audio_files(harness) == []
    assert not (harness.settings.audio_dir / "chunks" / recording_id).exists()
    results = harness.search("議事録")["results"]
    assert [r["citation"]["recording_id"] for r in results] == [recording_id]
    recording = harness.get(f"/v1/recordings/{recording_id}").json()
    assert recording["audio_retention"]["purged"] is True
    assert recording["status"] == "transcribed"
    assert len(recording["provenance"]["content_sha256"]) == 64
    assert recording["time_basis"] == "device_recorded_at"
    assert _purge(harness)["recordings_purged"] == 0  # idempotent


def test_untrusted_timestamp_leaves_recording_time_unknown_and_retention_falls_back_to_receipt(
    harness: Harness,
) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=21), recorded_at="2026-11-25T10:00:00")  # no UTC offset

    recording = harness.get(f"/v1/recordings/{recording_id}").json()

    assert recording["time_basis"] == "unknown"
    assert recording["occurred_at"] is None
    assert recording["recording_time"]["trust"] == "unknown"
    assert recording["recording_time"]["source_utc_offset"] is None
    assert recording["provenance"]["recorded_at_basis"] == "unparseable_or_missing_utc_offset"
    assert recording["audio_retention"]["expires_at"] == "2026-12-11T03:00:00.000Z"
    assert recording["audio_retention"]["basis"] == "server_received_at_fallback"


def test_future_device_timestamp_is_not_trusted(harness: Harness) -> None:
    future = (harness.clock() + timedelta(hours=2)).isoformat()
    recording_id = harness.upload_ok(standard_wav(seed=22), recorded_at=future)

    assert harness.get(f"/v1/recordings/{recording_id}").json()["provenance"]["recorded_at_basis"] == "in_future"


def test_audio_already_past_retention_is_rejected_at_intake(harness: Harness) -> None:
    old = (harness.clock() - timedelta(days=11)).isoformat()

    response = harness.upload(standard_wav(seed=23), recorded_at=old)

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "recording_already_expired"
    assert _audio_files(harness) == []


def test_queued_job_fails_when_audio_expires_before_transcription(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=24))
    harness.clock.advance(days=10, seconds=1)

    assert _purge(harness)["recordings_purged"] == 1

    job = harness.job_for(recording_id)
    assert job["status"] == "failed"
    assert job["last_error"] == "audio expired before transcription completed"
    assert harness.make_worker().run_once() is False
    retry = harness.client.post(f"/v1/admin/jobs/{job['job_id']}/retry", headers=harness.auth("admin"))
    assert retry.status_code == 409
