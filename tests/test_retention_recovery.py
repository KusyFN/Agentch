"""Retention purge survives per-recording filesystem failures and recovers on the next run.

All files live under the pytest tmp_path audio root; failures are injected with monkeypatch.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path

import pytest
from conftest import Harness, standard_wav, texts_script

from agentch.providers import FakeTranscriptionProvider
from agentch.storage import AudioStore


def _purge(harness: Harness) -> dict:
    response = harness.client.post("/v1/admin/retention/purge", headers=harness.auth("admin"))
    assert response.status_code == 200, response.text
    return response.json()


def _files_of(harness: Harness, recording_id: str) -> list[Path]:
    root = harness.settings.audio_dir
    originals = [p for p in (root / "originals").glob(f"{recording_id}.*") if p.is_file()]
    chunks = [p for p in (root / "chunks" / recording_id).rglob("*") if p.is_file()]
    return originals + chunks


def _two_transcribed_expired(harness: Harness) -> tuple[str, str]:
    """Two transcribed recordings; `first` expires an hour before `second`, both expired afterwards."""
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    first = harness.upload_ok(standard_wav(seed=60), recorded_at=(harness.clock() - timedelta(hours=2)).isoformat())
    second = harness.upload_ok(standard_wav(seed=61), recorded_at=(harness.clock() - timedelta(hours=1)).isoformat())
    texts[first] = ["予算会議の結論を共有", "来週までに資料作成"]
    texts[second] = ["採用面接の振り返り", "次回は金曜日"]
    harness.drain(worker)
    assert len(_files_of(harness, first)) == 3 and len(_files_of(harness, second)) == 3
    harness.clock.advance(days=10, seconds=1)
    return first, second


def _fail_original_of(monkeypatch: pytest.MonkeyPatch, recording_id: str) -> list[str]:
    calls: list[str] = []
    real = AudioStore.delete_file

    def flaky(self: AudioStore, relative_path: str) -> None:
        if relative_path.startswith(f"originals/{recording_id}"):
            calls.append(relative_path)
            raise PermissionError(13, "Permission denied", str(self.resolve(relative_path)))
        real(self, relative_path)

    monkeypatch.setattr(AudioStore, "delete_file", flaky)
    return calls


def _assert_text_and_provenance_kept(harness: Harness, recording_id: str, term: str) -> None:
    results = harness.search(term)["results"]
    assert recording_id in [r["citation"]["recording_id"] for r in results]
    recording = harness.get(f"/v1/recordings/{recording_id}").json()
    assert recording["status"] == "transcribed"
    assert len(recording["provenance"]["content_sha256"]) == 64


def test_permission_error_on_one_recording_does_not_block_the_next_and_recovers(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    first, second = _two_transcribed_expired(harness)
    calls = _fail_original_of(monkeypatch, first)

    with caplog.at_level(logging.WARNING, logger="agentch.retention"):
        report = _purge(harness)

    assert calls, "injected failure was not exercised"
    # second is fully purged; first had its two chunks deleted but keeps its original.
    assert report == {"recordings_purged": 1, "files_deleted": 5, "stale_incoming_removed": 0}
    assert _files_of(harness, second) == []
    remaining = _files_of(harness, first)
    assert [p.parent.name for p in remaining] == ["originals"]
    first_view = harness.get(f"/v1/recordings/{first}").json()
    assert first_view["audio_retention"]["purged"] is False
    assert harness.get(f"/v1/recordings/{second}").json()["audio_retention"]["purged"] is True
    # No filesystem path leaks into logs or the API response.
    audio_root = str(harness.settings.audio_dir)
    assert audio_root not in caplog.text and "originals/" not in caplog.text
    assert audio_root not in str(first_view) and "originals/" not in str(first_view)
    assert first in caplog.text and "PermissionError" in caplog.text

    # Another failing run neither recounts already-deleted chunks nor marks it purged.
    assert _purge(harness) == {"recordings_purged": 0, "files_deleted": 0, "stale_incoming_removed": 0}

    monkeypatch.undo()
    report = _purge(harness)

    assert report == {"recordings_purged": 1, "files_deleted": 1, "stale_incoming_removed": 0}
    assert _files_of(harness, first) == []
    assert not (harness.settings.audio_dir / "chunks" / first).exists()
    assert harness.get(f"/v1/recordings/{first}").json()["audio_retention"]["purged"] is True
    _assert_text_and_provenance_kept(harness, first, "予算会議")
    _assert_text_and_provenance_kept(harness, second, "採用面接")
    assert _purge(harness) == {"recordings_purged": 0, "files_deleted": 0, "stale_incoming_removed": 0}


def test_chunk_directory_failure_keeps_recording_unpurged_until_it_succeeds(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _two_transcribed_expired(harness)
    untracked = harness.settings.audio_dir / "chunks" / first / "9999.wav"
    untracked.write_bytes(b"unregistered derivative")
    real = AudioStore.delete_chunk_dir

    def flaky(self: AudioStore, recording_id: str) -> None:
        if recording_id == first:
            raise PermissionError(13, "Permission denied")
        real(self, recording_id)

    monkeypatch.setattr(AudioStore, "delete_chunk_dir", flaky)
    report = _purge(harness)

    assert report["recordings_purged"] == 1
    assert untracked.exists()
    assert harness.get(f"/v1/recordings/{first}").json()["audio_retention"]["purged"] is False
    assert _files_of(harness, second) == []

    monkeypatch.undo()
    assert _purge(harness)["recordings_purged"] == 1
    assert not untracked.exists()
    assert _files_of(harness, first) == []


def test_untracked_chunks_of_an_expired_recording_are_removed(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=62))  # still queued: no registered chunks yet
    stray = harness.settings.audio_dir / "chunks" / recording_id / "0000.wav"
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_bytes(b"written by a worker that crashed before registering it")
    harness.clock.advance(days=10, seconds=1)

    assert _purge(harness)["recordings_purged"] == 1
    assert not stray.parent.exists()
    assert _files_of(harness, recording_id) == []


def test_chunks_reappearing_after_purge_are_removed_without_touching_active_or_unknown_dirs(
    harness: Harness,
) -> None:
    expired = harness.upload_ok(standard_wav(seed=63))
    harness.clock.advance(days=10, seconds=1)
    assert _purge(harness)["recordings_purged"] == 1
    active = harness.upload_ok(standard_wav(seed=64))  # fresh, not expired
    chunks = harness.settings.audio_dir / "chunks"
    late = chunks / expired / "0000.wav"
    active_chunk = chunks / active / "0000.wav"
    unknown = chunks / "not-a-recording" / "keep.wav"
    for path in (late, active_chunk, unknown):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    assert _purge(harness)["recordings_purged"] == 0

    assert not late.parent.exists()
    assert active_chunk.exists()
    assert unknown.exists()
    assert any((harness.settings.audio_dir / "originals").glob(f"{active}.*"))


def test_misconfigured_chunk_link_never_touches_the_other_recording(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    """Synthetic misconfiguration: an expired recording's chunk dir is a link to an active one's."""
    import shutil

    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    expired = harness.upload_ok(standard_wav(seed=65))
    texts[expired] = ["古い録音", "期限切れ"]
    harness.drain(worker)
    harness.clock.advance(days=10, seconds=1)
    active = harness.upload_ok(standard_wav(seed=66))
    texts[active] = ["新しい録音", "保持中"]
    harness.drain(worker)
    active_files = _files_of(harness, active)
    assert len(active_files) == 3

    chunks = harness.settings.audio_dir / "chunks"
    shutil.rmtree(chunks / expired)
    (chunks / expired).symlink_to(chunks / active, target_is_directory=True)

    with caplog.at_level(logging.WARNING, logger="agentch.retention"):
        report = _purge(harness)

    assert report["recordings_purged"] == 0  # refused, left for an operator, retried next run
    assert all(p.exists() for p in active_files)
    assert _files_of(harness, active) == active_files
    assert harness.get(f"/v1/recordings/{expired}").json()["audio_retention"]["purged"] is False
    assert "StoragePathError" in caplog.text and str(harness.settings.audio_dir) not in caplog.text

    (chunks / expired).unlink()  # operator removes the link; the next run completes
    assert _purge(harness)["recordings_purged"] == 1
    assert all(p.exists() for p in active_files)


def test_overlapping_purges_count_each_file_and_recording_once(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentch.db import connect
    from agentch.retention import purge_expired_audio
    from agentch.timeutil import to_ms

    recording_id = harness.upload_ok(standard_wav(seed=67))
    harness.clock.advance(days=10, seconds=1)
    real = AudioStore.delete_file
    inner_reports = []

    def overlapping(self: AudioStore, relative_path: str) -> None:
        if not inner_reports:  # a second purge (e.g. the worker's) runs to completion mid-way
            inner_reports.append(None)
            conn = connect(harness.settings.db_path)
            try:
                inner_reports[0] = purge_expired_audio(conn, self, to_ms(harness.clock()))
            finally:
                conn.close()
        real(self, relative_path)

    monkeypatch.setattr(AudioStore, "delete_file", overlapping)
    outer = _purge(harness)

    inner = inner_reports[0]
    assert inner.recordings_purged + outer["recordings_purged"] == 1
    assert inner.files_deleted + outer["files_deleted"] == 1  # the single registered original
    assert _files_of(harness, recording_id) == []


def test_unlistable_chunks_dir_does_not_abort_the_run(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=68))
    harness.clock.advance(days=10, seconds=1)

    def unlistable(self: AudioStore) -> list[str]:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(AudioStore, "chunk_dir_names", unlistable)
    assert _purge(harness)["recordings_purged"] == 1
    assert _files_of(harness, recording_id) == []


def test_many_chunk_dirs_are_queried_in_batches(harness: Harness) -> None:
    chunks = harness.settings.audio_dir / "chunks"
    for index in range(1200):  # above SQLite's historical 999 bound-parameter limit
        (chunks / f"unknown-{index:04d}").mkdir()
    assert _purge(harness)["recordings_purged"] == 0
    assert (chunks / "unknown-1199").is_dir()


def test_incoming_sweep_skips_entries_it_cannot_remove(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import time

    incoming = harness.settings.audio_dir / "incoming"
    stuck, old = incoming / "stuck.part", incoming / "old.part"
    fresh = incoming / "fresh.part"
    for path in (stuck, old, fresh):
        path.write_bytes(b"partial")
    long_ago = time.time() - 3 * 24 * 60 * 60
    os.utime(stuck, (long_ago, long_ago))
    os.utime(old, (long_ago, long_ago))
    real_unlink = Path.unlink

    def flaky(self: Path, missing_ok: bool = False) -> None:
        if self.name == "stuck.part":
            raise PermissionError(13, "Permission denied")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", flaky)
    assert AudioStore(harness.settings.audio_dir).sweep_incoming() == 1
    assert stuck.exists() and not old.exists() and fresh.exists()
