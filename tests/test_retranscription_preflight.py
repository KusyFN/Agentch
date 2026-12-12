"""FR-03.4 first slice: read-only re-transcription preflight. Synthetic audio, fake provider, offline."""

from __future__ import annotations

import builtins
import io
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import Harness, standard_wav, texts_script

from agentch import retranscription_preflight
from agentch.db import connect
from agentch.providers import FakeTranscriptionProvider
from agentch.timeutil import from_ms, iso_from_ms


def _url(recording_id: str) -> str:
    return f"/v1/admin/recordings/{recording_id}/retranscription-preflight"


def _preflight(harness: Harness, recording_id: str) -> dict[str, Any]:
    response = harness.get(_url(recording_id), scope="admin")
    assert response.status_code == 200, response.text
    return response.json()


def _sql(harness: Harness, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
    conn = connect(harness.settings.db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def _dump(harness: Harness) -> str:
    conn = connect(harness.settings.db_path)
    try:
        return "\n".join(conn.iterdump())
    finally:
        conn.close()


def _original(harness: Harness, recording_id: str) -> Path:
    (row,) = _sql(harness, "SELECT relative_path FROM audio_files WHERE recording_id = ? AND kind = 'original'",
                  (recording_id,))
    return harness.settings.audio_dir / row[0]


class _Recorder:
    def __init__(self) -> None:
        self.texts: dict[str, list[str]] = {}
        self.calls = 0

    def __call__(self, context: Any) -> Any:
        self.calls += 1
        return texts_script(self.texts)(context)


@pytest.fixture
def transcribed(harness: Harness) -> tuple[str, _Recorder, Any]:
    """One successfully transcribed recording with one accepted task and one corrected segment."""
    recorder = _Recorder()
    worker = harness.make_worker(FakeTranscriptionProvider(script=recorder))
    recording_id = harness.upload_ok(standard_wav(seed=91), recorded_at="2026-11-30T10:00:00+09:00")
    recorder.texts[recording_id] = ["資料は明日までに私が送ります。", "よろしくお願いします"]
    harness.drain(worker)
    (task,) = harness.get("/v1/tasks").json()["tasks"]
    accepted = harness.client.patch(f"/v1/admin/tasks/{task['task_id']}", headers=harness.auth("admin"),
                                    json={"review_state": "accepted"})
    assert accepted.status_code == 200, accepted.text
    segment_ids = [r[0] for r in _sql(harness, "SELECT id FROM segments WHERE recording_id = ? ORDER BY start_ms",
                                      (recording_id,))]
    corrected = harness.client.post(
        f"/v1/admin/recordings/{recording_id}/segments/{segment_ids[-1]}/corrections",
        headers=harness.auth("admin"), json={"text": "よろしくお願いいたします"},
    )
    assert corrected.status_code == 200, corrected.text
    return recording_id, recorder, worker


def test_favorable_preflight_reports_facts_but_never_supports_execution(harness: Harness, transcribed: Any) -> None:
    recording_id, _, _ = transcribed
    body = _preflight(harness, recording_id)
    assert body["blockers"] == []
    assert body["preconditions_met"] is True
    assert body["execution_supported"] is False
    assert body["recheck_required"] is True
    assert body["cost_estimate"] is None
    assert body["checked_at"] == "2026-12-01T03:00:00.000Z"
    (expires,) = _sql(harness, "SELECT audio_expires_at_ms, duration_ms, speech_ms FROM recordings WHERE id = ?",
                      (recording_id,))
    assert body["preserved"] == {
        "original_duration_ms": expires[1], "speech_duration_ms": expires[2], "segments": 2,
        "revised_segments": 1, "revision_events": 1, "task_candidates": 1, "accepted_tasks": 1,
    }
    assert expires[1] == 9000
    # No paths, file names, provider/model, private notes or transcript text leak into the view.
    text = json.dumps(body, ensure_ascii=False)
    for secret in ("originals/", ".wav", "conversation", "fake", "よろしく", "資料", "relative_path", "provider"):
        assert secret not in text
    for misleading in ("eligible", "ready", "approved", "authorized", "scheduled", "queued"):
        assert misleading not in text.lower()


def test_preflight_writes_nothing_reads_no_audio_and_calls_no_provider(
    harness: Harness, transcribed: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording_id, recorder, worker = transcribed
    path = _original(harness, recording_id)
    before_db, before_bytes, before_stat = _dump(harness), path.read_bytes(), os.stat(path)
    calls_before = recorder.calls
    audio_root = str(harness.settings.audio_dir.resolve())
    real_open, real_io_open = builtins.open, io.open

    def guarded(real: Callable[..., Any]) -> Callable[..., Any]:
        def opener(file: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(file, (str, os.PathLike)) and str(Path(file).resolve()).startswith(audio_root):
                raise AssertionError("preflight opened audio")
            return real(file, *args, **kwargs)
        return opener

    monkeypatch.setattr(builtins, "open", guarded(real_open))
    monkeypatch.setattr(io, "open", guarded(real_io_open))
    for _ in range(3):
        assert _preflight(harness, recording_id)["preconditions_met"] is True
    monkeypatch.undo()
    assert _dump(harness) == before_db
    assert path.read_bytes() == before_bytes
    assert os.stat(path).st_mtime_ns == before_stat.st_mtime_ns
    assert recorder.calls == calls_before
    assert worker.run_once() is False  # nothing was enqueued
    assert recorder.calls == calls_before


def test_admin_scope_required(harness: Harness, transcribed: Any) -> None:
    recording_id, _, _ = transcribed
    for scope in ("read", "ingest"):
        assert harness.get(_url(recording_id), scope=scope).status_code == 403
    assert harness.client.get(_url(recording_id)).status_code == 401
    missing = harness.get(_url("rec_" + "0" * 32), scope="admin")
    assert missing.status_code == 404
    assert harness.get("/v1/admin/recordings/bad/retranscription-preflight", scope="admin").status_code == 422


def test_audio_deadline_is_exact(harness: Harness, transcribed: Any) -> None:
    recording_id, _, _ = transcribed
    ((expires_ms,),) = _sql(harness, "SELECT audio_expires_at_ms FROM recordings WHERE id = ?", (recording_id,))
    harness.clock.now = from_ms(expires_ms - 1)
    body = _preflight(harness, recording_id)
    assert body["blockers"] == [] and body["preconditions_met"] is True
    assert body["audio_expires_at"] == iso_from_ms(expires_ms)
    assert body["checked_at"] == iso_from_ms(expires_ms - 1)
    harness.clock.now = from_ms(expires_ms)
    body = _preflight(harness, recording_id)
    assert body["blockers"] == ["audio_expired"]
    assert body["preconditions_met"] is False and body["execution_supported"] is False


def _mutate_inflight(h: Harness, rid: str) -> None:
    _sql(h, "UPDATE jobs SET status = 'running', inflight_chunk_id = (SELECT MIN(id) FROM chunks WHERE recording_id = ?)"
            " WHERE recording_id = ?", (rid, rid))


def _mutate_uncertain_after_success(h: Harness, rid: str) -> None:
    _sql(h, "UPDATE jobs SET inflight_chunk_id = 1 WHERE recording_id = ?", (rid,))


def _mutate_failed(h: Harness, rid: str) -> None:
    _sql(h, "UPDATE jobs SET status = 'failed' WHERE recording_id = ?", (rid,))
    _sql(h, "UPDATE recordings SET status = 'failed' WHERE id = ?", (rid,))


def _mutate_purged(h: Harness, rid: str) -> None:
    _sql(h, "UPDATE recordings SET audio_purged_at_ms = 1 WHERE id = ?", (rid,))
    _sql(h, "UPDATE audio_files SET deleted_at_ms = 1 WHERE recording_id = ?", (rid,))


def _mutate_no_duration(h: Harness, rid: str) -> None:
    _sql(h, "UPDATE recordings SET duration_ms = NULL WHERE id = ?", (rid,))


def _mutate_original_row_gone(h: Harness, rid: str) -> None:
    _sql(h, "UPDATE audio_files SET deleted_at_ms = 1 WHERE recording_id = ? AND kind = 'original'", (rid,))


def _mutate_second_original(h: Harness, rid: str) -> None:
    _sql(h, """INSERT INTO audio_files (recording_id, kind, relative_path, byte_size, created_at_ms, expires_at_ms)
               SELECT recording_id, 'original', relative_path || '.dup', byte_size, created_at_ms, expires_at_ms
               FROM audio_files WHERE recording_id = ? AND kind = 'original'""", (rid,))


def _mutate_row_size_conflict(h: Harness, rid: str) -> None:
    _sql(h, "UPDATE audio_files SET byte_size = byte_size + 1 WHERE recording_id = ? AND kind = 'original'", (rid,))


def _mutate_unsafe_path(h: Harness, rid: str) -> None:
    _sql(h, "UPDATE audio_files SET relative_path = '../escape.wav' WHERE recording_id = ? AND kind = 'original'",
         (rid,))


def _mutate_file_deleted(h: Harness, rid: str) -> None:
    _original(h, rid).unlink()


def _mutate_file_resized(h: Harness, rid: str) -> None:
    with _original(h, rid).open("ab") as handle:
        handle.write(b"\0")


def _mutate_symlink(h: Harness, rid: str) -> None:
    path = _original(h, rid)
    target = path.with_name("elsewhere.wav")
    path.rename(target)
    path.symlink_to(target)


def _mutate_linked_dir(h: Harness, rid: str) -> None:
    originals = h.settings.audio_dir / "originals"
    moved = h.settings.audio_dir / "originals-real"
    originals.rename(moved)
    originals.symlink_to(moved, target_is_directory=True)


def _mutate_directory(h: Harness, rid: str) -> None:
    path = _original(h, rid)
    path.unlink()
    path.mkdir()


def _mutate_job_missing(h: Harness, rid: str) -> None:
    _sql(h, "DELETE FROM jobs WHERE recording_id = ?", (rid,))


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (_mutate_inflight, ["job_not_succeeded", "provider_call_uncertain"]),
        (_mutate_uncertain_after_success, ["provider_call_uncertain"]),
        (_mutate_failed, ["recording_not_transcribed", "job_not_succeeded"]),
        (_mutate_job_missing, ["job_missing"]),
        (_mutate_purged, ["audio_purged", "original_audio_missing"]),
        (_mutate_no_duration, ["original_metadata_missing"]),
        (_mutate_original_row_gone, ["original_audio_missing"]),
        (_mutate_second_original, ["original_audio_conflict"]),
        (_mutate_row_size_conflict, ["original_audio_conflict"]),
        (_mutate_unsafe_path, ["original_audio_path_unsafe"]),
        (_mutate_file_deleted, ["original_audio_file_missing"]),
        (_mutate_file_resized, ["original_audio_size_mismatch"]),
        (_mutate_symlink, ["original_audio_path_unsafe"]),
        (_mutate_linked_dir, ["original_audio_path_unsafe"]),
        (_mutate_directory, ["original_audio_unreadable"]),
    ],
)
def test_fail_closed_blockers(
    harness: Harness, transcribed: Any, mutate: Callable[[Harness, str], None], expected: list[str]
) -> None:
    recording_id, recorder, _ = transcribed
    calls = recorder.calls
    mutate(harness, recording_id)
    before = _dump(harness)
    body = _preflight(harness, recording_id)
    assert body["blockers"] == expected
    assert body["preconditions_met"] is False and body["execution_supported"] is False
    assert _dump(harness) == before
    assert recorder.calls == calls
    assert not (harness.settings.audio_dir / "escape.wav").exists()


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root bypasses file modes")
def test_unreadable_original_is_blocked(harness: Harness, transcribed: Any) -> None:
    recording_id, _, _ = transcribed
    path = _original(harness, recording_id)
    path.chmod(0)
    try:
        assert _preflight(harness, recording_id)["blockers"] == ["original_audio_unreadable"]
    finally:
        path.chmod(0o600)


def test_queued_recording_is_blocked_and_not_processed(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=92))
    body = _preflight(harness, recording_id)
    assert body["blockers"] == ["recording_not_transcribed", "job_not_succeeded", "original_metadata_missing"]
    assert body["preserved"]["segments"] == 0 and body["preserved"]["original_duration_ms"] is None
    ((status,),) = _sql(harness, "SELECT status FROM jobs WHERE recording_id = ?", (recording_id,))
    assert status == "queued"


def test_segment_and_transcript_erasure_block(harness: Harness, transcribed: Any) -> None:
    recording_id, _, _ = transcribed
    admin = harness.auth("admin")
    ((segment_id,),) = _sql(harness, "SELECT MIN(id) FROM segments WHERE recording_id = ?", (recording_id,))
    base = f"/v1/admin/recordings/{recording_id}/segments/{segment_id}/erasure"
    preview = harness.client.post(f"{base}/preview", headers=admin,
                                  json={"recording_id": recording_id, "segment_id": segment_id}).json()
    confirmed = harness.client.post(base, headers=admin, json={"recording_id": recording_id, "segment_id": segment_id,
                                                               "preview_token": preview["preview_token"],
                                                               "confirm": True})
    assert confirmed.status_code == 200, confirmed.text
    assert _preflight(harness, recording_id)["blockers"] == ["segment_erased"]

    base = f"/v1/admin/recordings/{recording_id}/transcript-erasure"
    preview = harness.client.post(f"{base}/preview", headers=admin, json={"recording_id": recording_id}).json()
    confirmed = harness.client.post(base, headers=admin, json={"recording_id": recording_id,
                                                               "preview_token": preview["preview_token"],
                                                               "confirm": True})
    assert confirmed.status_code == 200, confirmed.text
    body = _preflight(harness, recording_id)
    assert body["blockers"] == ["transcript_erased", "segment_erased"]
    assert body["preserved"]["segments"] == 0


def test_looping_audio_root_is_a_bounded_blocker(tmp_path: Path) -> None:
    from agentch.storage import AudioStore

    loop = tmp_path / "audio"
    loop.symlink_to(loop)  # self-referencing link: resolve() raises RuntimeError (<3.13) or OSError
    rid = "rec_" + "0" * 32
    blockers = retranscription_preflight._storage_blockers(AudioStore(loop), rid, f"originals/{rid}.wav", 10)
    assert blockers == ["original_audio_unreadable"]


def test_blocker_codes_are_a_fixed_unique_vocabulary() -> None:
    codes = retranscription_preflight.BLOCKER_CODES
    assert len(codes) == len(set(codes)) == 15
