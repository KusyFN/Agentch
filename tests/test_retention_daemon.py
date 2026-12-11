"""Dedicated retention scheduler (`agentch retention`). Synthetic audio only; no network, provider key or Docker."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import sqlite3
import threading
import time
from datetime import timedelta
from pathlib import Path

import pytest
from conftest import Harness, standard_wav

from agentch import worker as worker_module
from agentch.cli import main
from agentch.config import ConfigError, Settings
from agentch.db import connect, connect_existing, init_db
from agentch.jobs import AUDIO_EXPIRED_REASON
from agentch.retention import PurgeReport, purge_expired_audio
from agentch.retention_daemon import (
    BACKLOG_DELAY_SECONDS,
    LOCK_FILE_NAME,
    RETRY_BASE_SECONDS,
    STATUS_FILE_NAME,
    RetentionScheduler,
    _try_lock,
    check_status,
)
from agentch.storage import AudioStore
from agentch.timeutil import to_ms


def _two_recordings(harness: Harness) -> tuple[str, str]:
    """Returns (old, fresh): old was recorded 1 day ago, fresh now; both transcribed."""
    worker = harness.make_worker()
    old = harness.upload_ok(standard_wav(seed=70), recorded_at=(harness.clock() - timedelta(days=1)).isoformat())
    fresh = harness.upload_ok(standard_wav(seed=71))
    harness.drain(worker)
    return old, fresh


def _recording(harness: Harness, recording_id: str) -> dict:
    return harness.get(f"/v1/recordings/{recording_id}").json()


def _segments(harness: Harness, recording_id: str) -> list[dict]:
    return harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]


def _audio_paths(harness: Harness, recording_id: str) -> list[Path]:
    root = harness.settings.audio_dir
    return [p for p in (root / "originals").glob(f"{recording_id}*")] + [
        p for p in (root / "chunks" / recording_id).rglob("*") if p.is_file()
    ]


def _status(settings: Settings) -> dict:
    return json.loads((settings.data_dir / STATUS_FILE_NAME).read_text(encoding="utf-8"))


def test_startup_cycle_purges_expired_audio_and_keeps_text_and_unexpired_audio(harness: Harness) -> None:
    old, fresh = _two_recordings(harness)
    assert _audio_paths(harness, old) and _audio_paths(harness, fresh)
    harness.clock.advance(days=9, seconds=1)  # old: 10 days + 1 s; fresh: 9 days + 1 s

    scheduler = RetentionScheduler(harness.settings, clock=harness.clock)
    stop = threading.Event()
    delays: list[float] = []

    def wait(delay: float) -> None:
        delays.append(delay)
        stop.set()

    scheduler.run_forever(stop, wait=wait)

    assert scheduler.cycles == 1  # the startup purge ran before the first wait
    assert delays == [harness.settings.purge_interval_seconds]
    assert _audio_paths(harness, old) == []
    assert _recording(harness, old)["audio_retention"]["purged"] is True
    assert _recording(harness, old)["status"] == "transcribed"
    assert _segments(harness, old) and all(s["text"] for s in _segments(harness, old))
    assert _audio_paths(harness, fresh)
    assert _recording(harness, fresh)["audio_retention"]["purged"] is False
    assert _segments(harness, fresh)
    status = _status(harness.settings)
    assert status["state"] == "ok" and status["consecutive_failures"] == 0
    assert status["last_report"] == {"recordings_purged": 1, "files_deleted": 3, "stale_incoming_removed": 0}
    healthy, summary = check_status(harness.settings, to_ms(harness.clock()))
    assert healthy and summary["state"] == "ok"
    assert str(harness.settings.data_dir) not in json.dumps(summary)


def test_repeated_cycles_are_idempotent_and_purge_audio_that_expires_later(harness: Harness) -> None:
    old, fresh = _two_recordings(harness)
    scheduler = RetentionScheduler(harness.settings, clock=harness.clock)

    first = scheduler.run_cycle()
    assert first.state == "ok" and first.report == PurgeReport(0, 0, 0)
    assert _audio_paths(harness, old) and _audio_paths(harness, fresh)

    harness.clock.advance(days=9, seconds=1)
    assert scheduler.run_cycle().report.recordings_purged == 1
    again = scheduler.run_cycle()
    assert again.report == PurgeReport(0, 0, 0)  # nothing double counted
    assert scheduler.next_delay_seconds(again) == harness.settings.purge_interval_seconds
    assert _audio_paths(harness, fresh)

    harness.clock.advance(days=1)
    assert scheduler.run_cycle().report.recordings_purged == 1
    assert _audio_paths(harness, fresh) == []
    assert _segments(harness, fresh)


def test_transient_errors_back_off_then_return_to_the_regular_cycle(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    old, fresh = _two_recordings(harness)
    harness.clock.advance(days=9, seconds=1)
    failures = [sqlite3.OperationalError("database is locked at /secret/path"), OSError("/secret/path")]

    def flaky(conn, store, now_ms, **kwargs):
        if failures:
            raise failures.pop(0)
        return purge_expired_audio(conn, store, now_ms, **kwargs)

    scheduler = RetentionScheduler(harness.settings, clock=harness.clock, purge=flaky)
    caplog.set_level(logging.INFO)

    first = scheduler.run_cycle()
    assert first.state == "failed" and first.error_class == "OperationalError"
    assert scheduler.next_delay_seconds(first) == RETRY_BASE_SECONDS
    assert _audio_paths(harness, old)  # failed closed: nothing deleted, nothing marked purged
    assert _recording(harness, old)["audio_retention"]["purged"] is False
    healthy, summary = check_status(harness.settings, to_ms(harness.clock()))
    assert not healthy and summary["last_error_class"] == "OperationalError" and summary["consecutive_failures"] == 1

    second = scheduler.run_cycle()
    assert second.state == "failed" and second.error_class == "OSError"
    assert scheduler.next_delay_seconds(second) == RETRY_BASE_SECONDS * 2

    third = scheduler.run_cycle()
    assert third.state == "ok" and third.report.recordings_purged == 1
    assert scheduler.consecutive_failures == 0
    assert scheduler.next_delay_seconds(third) == harness.settings.purge_interval_seconds
    assert _audio_paths(harness, old) == [] and _audio_paths(harness, fresh)
    assert check_status(harness.settings, to_ms(harness.clock()))[0]
    # Observable retries without paths or messages.
    assert "retention cycle failed (OperationalError)" in caplog.text
    assert "/secret/path" not in caplog.text
    assert "/secret/path" not in (harness.settings.data_dir / STATUS_FILE_NAME).read_text(encoding="utf-8")


def test_retry_delay_is_clipped_to_the_interval(harness: Harness) -> None:
    settings = dataclasses.replace(harness.settings, purge_interval_seconds=40)

    def broken(*args, **kwargs):
        raise sqlite3.DatabaseError("boom")

    scheduler = RetentionScheduler(settings, clock=harness.clock, purge=broken)
    delays = [scheduler.next_delay_seconds(scheduler.run_cycle()) for _ in range(25)]
    assert delays[:3] == [15, 30, 40]
    assert max(delays) == 40


@pytest.mark.parametrize("interval", [0, 5, 9.9, 3601, -1])
def test_out_of_range_interval_is_rejected(settings: Settings, interval: float) -> None:
    with pytest.raises(ConfigError, match="AGENTCH_PURGE_INTERVAL_SECONDS"):
        RetentionScheduler(dataclasses.replace(settings, purge_interval_seconds=interval))


def test_missing_database_fails_closed_without_creating_one(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    settings.data_dir.mkdir()
    calls: list[int] = []
    scheduler = RetentionScheduler(settings, purge=lambda *a, **k: calls.append(1))

    result = scheduler.run_cycle()

    assert result.state == "failed" and result.error_class == "RetentionPreconditionError"
    assert calls == []
    assert not settings.db_path.exists()


def test_missing_audio_directory_fails_closed(harness: Harness) -> None:
    old, _ = _two_recordings(harness)
    harness.clock.advance(days=9, seconds=1)
    chunks = harness.settings.audio_dir / "chunks"
    moved = harness.settings.audio_dir / "chunks-moved"
    chunks.rename(moved)

    result = RetentionScheduler(harness.settings, clock=harness.clock).run_cycle()

    assert result.state == "failed"
    assert _recording(harness, old)["audio_retention"]["purged"] is False


def test_second_scheduler_skips_while_the_lock_is_held(harness: Harness) -> None:
    old, _ = _two_recordings(harness)
    harness.clock.advance(days=9, seconds=1)
    calls: list[int] = []
    scheduler = RetentionScheduler(harness.settings, clock=harness.clock, purge=lambda *a, **k: calls.append(1))
    held = _try_lock(harness.settings.data_dir / LOCK_FILE_NAME)
    assert held is not None
    try:
        result = scheduler.run_cycle()
    finally:
        os.close(held)
    assert result.state == "busy"
    assert calls == []
    assert scheduler.consecutive_failures == 0
    assert scheduler.next_delay_seconds(result) == RETRY_BASE_SECONDS
    # Lock released: the real scheduler now runs.
    assert RetentionScheduler(harness.settings, clock=harness.clock).run_cycle().report.recordings_purged == 1


def test_overlapping_manual_purge_is_not_double_counted(harness: Harness) -> None:
    old, _ = _two_recordings(harness)
    harness.clock.advance(days=9, seconds=1)
    manual = harness.client.post("/v1/admin/retention/purge", headers=harness.auth("admin")).json()
    assert manual["recordings_purged"] == 1

    result = RetentionScheduler(harness.settings, clock=harness.clock).run_cycle()

    assert result.state == "ok" and result.report == PurgeReport(0, 0, 0)


def test_cycle_is_bounded_and_a_full_batch_schedules_a_prompt_follow_up(harness: Harness) -> None:
    worker = harness.make_worker()
    ids = [
        harness.upload_ok(standard_wav(seed=80 + i), recorded_at=(harness.clock() - timedelta(days=1)).isoformat())
        for i in range(3)
    ]
    harness.drain(worker)
    harness.clock.advance(days=9, seconds=1)
    scheduler = RetentionScheduler(harness.settings, clock=harness.clock, max_recordings=2)

    first = scheduler.run_cycle()
    assert first.report.recordings_purged == 2 and first.backlog
    assert scheduler.next_delay_seconds(first) == BACKLOG_DELAY_SECONDS
    second = scheduler.run_cycle()
    assert second.report.recordings_purged == 1 and not second.backlog
    assert all(_recording(harness, rid)["audio_retention"]["purged"] for rid in ids)


class _FailingStore(AudioStore):
    """Synthetic deletion failures for chosen recording ids (no real files are made undeletable)."""

    def __init__(self, root: Path, failing: set[str]) -> None:
        super().__init__(root)
        self.failing = failing

    def delete_file(self, relative_path: str) -> None:
        if any(rid in relative_path for rid in self.failing):
            raise PermissionError(f"/secret/{relative_path}")
        super().delete_file(relative_path)

    def delete_chunk_dir(self, recording_id: str) -> None:
        if recording_id in self.failing:
            raise PermissionError("/secret/chunks")
        super().delete_chunk_dir(recording_id)


def _staggered_expired(harness: Harness, count: int) -> list[str]:
    """Recordings with distinct, increasing deadlines (index 0 expires first), all expired afterwards."""
    worker = harness.make_worker()
    ids = [
        harness.upload_ok(
            standard_wav(seed=100 + i),
            recorded_at=(harness.clock() - timedelta(days=1, minutes=10 * (count - i))).isoformat(),
        )
        for i in range(count)
    ]
    harness.drain(worker)
    harness.clock.advance(days=9, seconds=1)
    return ids


def test_permanent_early_failures_do_not_starve_later_recordings_and_status_recovers(
    harness: Harness, caplog: pytest.LogCaptureFixture
) -> None:
    early_a, early_b, late_a, late_b = _staggered_expired(harness, 4)
    store = _FailingStore(harness.settings.audio_dir, {early_a, early_b})
    scheduler = RetentionScheduler(harness.settings, clock=harness.clock, store=store, max_recordings=2)
    caplog.set_level(logging.INFO)

    # Batch 1: the two earliest deadlines are selected and both fail. Still a full selected batch.
    first = scheduler.run_cycle()
    assert first.state == "degraded" and first.report.recordings_purged == 0 and first.failed_this_cycle == 2
    assert first.backlog and scheduler.next_delay_seconds(first) == BACKLOG_DELAY_SECONDS
    healthy, summary = check_status(harness.settings, to_ms(harness.clock()))
    assert not healthy and summary["recordings_with_deletion_failures"] == 2

    # Batch 2: the cursor moved past the failures; the later recordings are purged and counted.
    second = scheduler.run_cycle()
    assert second.state == "degraded" and second.report.recordings_purged == 2 and second.failed_this_cycle == 0
    assert _audio_paths(harness, late_a) == [] and _audio_paths(harness, late_b) == []
    status = _status(harness.settings)
    assert status["last_report"]["recordings_purged"] == 2 and status["recordings_with_deletion_failures"] == 2
    assert not check_status(harness.settings, to_ms(harness.clock()))[0]

    # End of the pass: a short (empty) batch wraps the cursor and waits the regular interval.
    third = scheduler.run_cycle()
    assert third.report.recordings_purged == 0 and not third.backlog
    assert scheduler.next_delay_seconds(third) == harness.settings.purge_interval_seconds
    still = scheduler.run_cycle()  # permanent failure: retried once per pass, no tight loop
    assert still.state == "degraded" and still.failed_this_cycle == 2
    assert _audio_paths(harness, early_a) and _recording(harness, early_a)["audio_retention"]["purged"] is False
    scheduler.run_cycle()  # finishes that pass (nothing after the failing rows)

    # The failure was transient after all: the next pass purges them and health recovers.
    store.failing.clear()
    recovered = scheduler.run_cycle()
    assert recovered.state == "ok" and recovered.report.recordings_purged == 2
    assert scheduler.failing_recordings == 0
    assert all(_recording(harness, rid)["audio_retention"]["purged"] for rid in (early_a, early_b, late_a, late_b))
    healthy, summary = check_status(harness.settings, to_ms(harness.clock()))
    assert healthy and summary["recordings_with_deletion_failures"] == 0
    assert "/secret" not in caplog.text
    assert "/secret" not in (harness.settings.data_dir / STATUS_FILE_NAME).read_text(encoding="utf-8")


def test_failure_purged_elsewhere_is_forgotten_and_new_expiries_are_picked_up(harness: Harness) -> None:
    early, late = _staggered_expired(harness, 2)
    store = _FailingStore(harness.settings.audio_dir, {early})
    scheduler = RetentionScheduler(harness.settings, clock=harness.clock, store=store, max_recordings=1)

    assert scheduler.run_cycle().state == "degraded"  # early fails
    assert scheduler.run_cycle().report.recordings_purged == 1  # late, despite the early failure
    # An operator fixes the cause and purges manually (unlocked, idempotent legacy path).
    manual = harness.client.post("/v1/admin/retention/purge", headers=harness.auth("admin")).json()
    assert manual["recordings_purged"] == 1
    result = scheduler.run_cycle()
    assert result.state == "ok" and scheduler.failing_recordings == 0
    assert check_status(harness.settings, to_ms(harness.clock()))[0]


def test_legacy_one_shot_purge_keeps_earliest_first_selection(harness: Harness) -> None:
    early, late = _staggered_expired(harness, 2)
    conn = connect(harness.settings.db_path)
    try:
        report = purge_expired_audio(conn, AudioStore(harness.settings.audio_dir), to_ms(harness.clock()),
                                     max_recordings=1)
    finally:
        conn.close()
    assert report.recordings_purged == 1
    assert _recording(harness, early)["audio_retention"]["purged"] is True
    assert _recording(harness, late)["audio_retention"]["purged"] is False


def test_linked_database_fails_closed(harness: Harness, tmp_path: Path) -> None:
    old, _ = _two_recordings(harness)
    harness.clock.advance(days=9, seconds=1)
    elsewhere = tmp_path / "elsewhere.sqlite3"
    harness.settings.db_path.rename(elsewhere)
    harness.settings.db_path.symlink_to(elsewhere)

    result = RetentionScheduler(harness.settings, clock=harness.clock).run_cycle()

    assert result.state == "failed" and result.error_class == "RetentionPreconditionError"
    assert _audio_paths(harness, old)


def test_audio_root_linked_to_the_data_directory_fails_closed(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    settings.data_dir.mkdir()
    settings.db_path.write_bytes(b"")
    (settings.data_dir / "originals").mkdir()
    (settings.data_dir / "chunks").mkdir()
    settings.audio_dir.symlink_to(settings.data_dir)
    calls: list[int] = []

    result = RetentionScheduler(settings, purge=lambda *a, **k: calls.append(1)).run_cycle()

    assert result.state == "failed" and result.error_class == "RetentionPreconditionError"
    assert calls == []


def test_stop_event_ends_the_loop_promptly(harness: Harness) -> None:
    scheduler = RetentionScheduler(harness.settings, clock=harness.clock)
    stop = threading.Event()
    thread = threading.Thread(target=scheduler.run_forever, args=(stop,))
    thread.start()
    deadline = time.monotonic() + 5
    while scheduler.cycles < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()  # what the SIGTERM handler does
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert scheduler.cycles == 1


def test_check_reports_no_status_and_stale_status(harness: Harness) -> None:
    healthy, summary = check_status(harness.settings, to_ms(harness.clock()))
    assert not healthy and summary["reason"] == "no_status_yet"
    RetentionScheduler(harness.settings, clock=harness.clock).run_cycle()
    assert check_status(harness.settings, to_ms(harness.clock()))[0]
    later = to_ms(harness.clock() + timedelta(seconds=2 * harness.settings.purge_interval_seconds + 121))
    assert not check_status(harness.settings, later)[0]


def test_check_rejects_old_ok_status_when_archive_becomes_inaccessible(harness: Harness) -> None:
    scheduler = RetentionScheduler(harness.settings, clock=harness.clock)
    assert scheduler.run_cycle().state == "ok"
    original_dir = harness.settings.audio_dir / "originals"
    original_dir.rename(original_dir.with_name("originals-offline"))
    assert scheduler.run_cycle().state == "failed"
    assert _status(harness.settings)["state"] == "ok"  # precondition failure did not write
    healthy, summary = check_status(harness.settings, to_ms(harness.clock()))
    assert not healthy and summary["reason"] == "archive_unavailable"


# --- worker integration and backward compatibility ----------------------------------------------


def test_retention_mode_defaults_to_worker_and_is_validated() -> None:
    assert Settings.from_env({}).retention_mode == "worker"
    assert Settings.from_env({"AGENTCH_RETENTION_MODE": " "}).retention_mode == "worker"
    assert Settings.from_env({"AGENTCH_RETENTION_MODE": "dedicated"}).retention_mode == "dedicated"
    with pytest.raises(ConfigError, match="AGENTCH_RETENTION_MODE"):
        Settings.from_env({"AGENTCH_RETENTION_MODE": "both"})


@pytest.mark.parametrize(("mode", "expected_purges"), [("worker", 1), ("dedicated", 0)])
def test_worker_periodic_purge_only_in_worker_mode(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, mode: str, expected_purges: int
) -> None:
    harness.settings = dataclasses.replace(harness.settings, retention_mode=mode)
    worker = harness.make_worker()
    stop = threading.Event()
    purges: list[int] = []
    monkeypatch.setattr(worker_module, "purge_expired_audio", lambda *a, **k: purges.append(1) or PurgeReport(0, 0, 0))

    def run_once() -> bool:
        stop.set()
        return False

    monkeypatch.setattr(worker, "run_once", run_once)
    worker.run_forever(stop)
    assert len(purges) == expected_purges


def test_dedicated_mode_worker_still_refuses_expired_audio_and_scheduler_purges_it(harness: Harness) -> None:
    harness.settings = dataclasses.replace(harness.settings, retention_mode="dedicated")
    old = harness.upload_ok(standard_wav(seed=90), recorded_at=(harness.clock() - timedelta(days=1)).isoformat())
    harness.clock.advance(days=9, seconds=1)  # expired before any worker ran
    worker = harness.make_worker()

    harness.drain(worker)

    job = harness.job_for(old)
    assert job["status"] == "failed" and AUDIO_EXPIRED_REASON in (job["last_error"] or "")
    assert _audio_paths(harness, old)  # the worker itself does not purge
    assert RetentionScheduler(harness.settings, clock=harness.clock).run_cycle().report.recordings_purged == 1
    assert _audio_paths(harness, old) == []


def test_cli_once_and_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setenv("AGENTCH_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AGENTCH_PURGE_INTERVAL_SECONDS", "60")
    monkeypatch.delenv("AGENTCH_TRANSCRIPTION_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    data = tmp_path / "data"

    assert main(["retention", "--check"]) == 1  # no cycle yet
    # Empty volume: --once fails and bootstraps nothing (the API or worker initializes the archive).
    assert main(["retention", "--once"]) == 1
    assert not data.exists()
    data.mkdir()
    assert main(["retention", "--once"]) == 1
    assert list(data.iterdir()) == []

    settings = Settings.from_env()
    init_db(settings.db_path)  # what the API/worker does on first start
    AudioStore(settings.audio_dir).ensure_layout()
    assert main(["retention", "--once"]) == 0
    assert main(["retention", "--check"]) == 0
    out = capsys.readouterr().out
    assert str(tmp_path) not in out

    linked = tmp_path / "linked"
    linked.symlink_to(data, target_is_directory=True)
    prior_status = (data / STATUS_FILE_NAME).read_bytes()
    monkeypatch.setenv("AGENTCH_DATA_DIR", str(linked))
    assert main(["retention", "--once"]) == 1
    assert main(["retention", "--check"]) == 1
    assert (data / STATUS_FILE_NAME).read_bytes() == prior_status


    monkeypatch.setenv("AGENTCH_PURGE_INTERVAL_SECONDS", "5")
    assert main(["retention", "--once"]) == 2


def test_service_retries_on_an_empty_volume_without_touching_it(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", purge_interval_seconds=60)
    settings.data_dir.mkdir()
    scheduler = RetentionScheduler(settings)
    stop = threading.Event()
    delays: list[float] = []

    def wait(delay: float) -> None:
        delays.append(delay)
        if len(delays) == 3:
            stop.set()

    scheduler.run_forever(stop, wait=wait)

    assert scheduler.cycles == 3 and scheduler.consecutive_failures == 3
    assert delays == [15.0, 30.0, 60.0]  # backoff, clipped to the interval
    assert list(settings.data_dir.iterdir()) == []  # no db, audio dirs, lock or status file


def test_linked_data_directory_is_not_touched(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    real.chmod(0o755)
    settings = Settings(data_dir=tmp_path / "data")
    settings.data_dir.symlink_to(real)

    result = RetentionScheduler(settings).run_cycle()

    assert result.state == "failed" and result.error_class == "RetentionPreconditionError"
    assert list(real.iterdir()) == []
    assert (real.stat().st_mode & 0o777) == 0o755


def test_database_removed_after_the_checks_is_not_recreated(harness: Harness) -> None:
    harness.settings.db_path.unlink()

    with pytest.raises(sqlite3.OperationalError):
        connect_existing(harness.settings.db_path)
    assert not harness.settings.db_path.exists()


@pytest.mark.parametrize(
    "override",
    [
        {"state": "failed"},
        {"state": "degraded"},
        {"state": None},
        {"consecutive_failures": 1},
        {"consecutive_failures": "0"},
        {"consecutive_failures": None},
        {"recordings_with_deletion_failures": -1},
        {"recordings_with_deletion_failures": True},
        {"recordings_failed_last_cycle": 2},
        {"recordings_failed_last_cycle": None},
        {"last_success_ms": 1.5},
    ],
)
def test_check_is_unhealthy_unless_ok_fresh_and_without_known_failures(harness: Harness, override: dict) -> None:
    RetentionScheduler(harness.settings, clock=harness.clock).run_cycle()
    now = to_ms(harness.clock())
    assert check_status(harness.settings, now)[0]
    path = harness.settings.data_dir / STATUS_FILE_NAME
    path.write_text(json.dumps({**json.loads(path.read_text()), **override}))

    assert not check_status(harness.settings, now)[0]
