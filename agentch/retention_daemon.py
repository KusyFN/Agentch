"""Dedicated audio retention scheduler: `agentch retention`.

Runs the existing purge_expired_audio once at startup and then periodically, independent of the
HTTP API and of the transcription worker (it needs no provider, API key, network or port). With
AGENTCH_RETENTION_MODE=dedicated the worker skips its own periodic purge; the worker still refuses
expired audio and keeps its lease fences, so deleting expired audio under a running job is safe.

Safety model:
- Deletion logic is the unchanged purge: only recordings whose audio_expires_at_ms has passed are
  touched, per-file progress is recorded, and overlapping runs (a manual `agentch purge`, the admin
  API route, a worker in "worker" mode) are idempotent (UPDATE rowcounts, missing files are no-ops).
- A non-blocking advisory lock (flock on <data_dir>/retention.lock) lets only one scheduler instance
  run a cycle at a time, e.g. during a rolling restart or an accidentally duplicated service. A busy
  lock skips the cycle; it is not a failure. Manual purges do not take the lock (idempotence suffices).
- Fail closed: a missing database file, a database that is a link or not a regular file, an
  unexpected schema version, missing audio directories, or an audio root that is not a dedicated
  directory (the root itself may be a link, as AudioStore documents, but not to / or to the data
  directory or one of its parents) abort the cycle before anything is deleted (an empty, newly
  created database would otherwise look like "nothing expired"). The scheduler never initializes an
  archive (the API or worker owns that): it opens the database with mode=rw (never creating it), a
  missing or linked data directory is refused, and these checks run before the lock or status file
  is created, so an uninitialized archive is left untouched. Any exception fails the cycle;
  nothing is reported as success, and the cycle is retried with bounded exponential backoff, never
  later than the regular interval.
- Bounded and fair: at most MAX_RECORDINGS_PER_CYCLE database-selected expired recordings per cycle,
  in (deadline, id) order starting after a rotation cursor. A full selected batch (successful or not)
  advances the cursor and schedules the next cycle after BACKLOG_DELAY_SECONDS; a short batch wraps
  the cursor to the earliest deadline and waits the regular interval. Recordings whose deletion keeps
  failing therefore cannot starve later ones and are retried once per pass. The legacy one-shot purge
  (`agentch purge`, admin route, worker mode) is unchanged. The interval must lie within
  [MIN_INTERVAL_SECONDS, MAX_INTERVAL_SECONDS].
- Deletion failures are visible: a cycle that completes while some selected recordings could not be
  deleted is "degraded", not "ok"; the status counts those recordings (ids are kept in memory only,
  bounded by MAX_TRACKED_FAILURES) and `--check` is unhealthy until every one of them has been
  purged by a later attempt (or by another purge). `--check` is healthy only for a fresh "ok" status
  whose failure counters are all valid and zero. Counts of the other, successful deletions are
  still reported. The set is rebuilt from scratch after a restart as rows are retried.
- The status file is written while the cycle's lock is held.
- Observable without leaking data: logs and the status file carry counts, timestamps and exception
  class names only, never paths, transcript text or secrets.
- Not a real-time guarantee: while the host is off or the service is stopped nothing is purged;
  the startup purge catches up on the next start. Expiry is applied within about one interval
  (plus cycle time) of the deadline while the service runs.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import sqlite3
import stat
import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agentch.config import ConfigError, Settings
from agentch.db import SCHEMA_VERSION, connect_existing
from agentch.retention import _IN_BATCH, BatchKey, BatchProgress, PurgeReport, purge_expired_audio
from agentch.storage import AudioStore
from agentch.timeutil import Clock, to_ms, utc_now

logger = logging.getLogger(__name__)

MIN_INTERVAL_SECONDS = 10.0
MAX_INTERVAL_SECONDS = 3600.0
RETRY_BASE_SECONDS = 15.0
MAX_RECORDINGS_PER_CYCLE = 1000
BACKLOG_DELAY_SECONDS = 1.0
# A status older than this many intervals (plus grace) makes `agentch retention --check` fail.
CHECK_STALE_INTERVALS = 2
CHECK_GRACE_SECONDS = 120.0
LOCK_FILE_NAME = "retention.lock"
STATUS_FILE_NAME = "retention-status.json"
MAX_STATUS_BYTES = 64 * 1024
# Bound on the in-memory set of recordings whose deletion keeps failing (ids only).
MAX_TRACKED_FAILURES = 10_000

PurgeFn = Callable[..., PurgeReport]
ConnectFn = Callable[[Path], sqlite3.Connection]


class RetentionPreconditionError(RuntimeError):
    """The archive is not in a state where purging is known to be safe; nothing was deleted."""


def retention_interval_seconds(settings: Settings) -> float:
    interval = float(settings.purge_interval_seconds)
    if not MIN_INTERVAL_SECONDS <= interval <= MAX_INTERVAL_SECONDS:
        raise ConfigError(
            f"AGENTCH_PURGE_INTERVAL_SECONDS must be between {MIN_INTERVAL_SECONDS:.0f} and "
            f"{MAX_INTERVAL_SECONDS:.0f} for the retention service, got {interval:g}"
        )
    return interval


@dataclass(frozen=True)
class CycleResult:
    # "ok"; "degraded" (cycle completed but some recordings' audio could not be deleted);
    # "failed" (cycle aborted, nothing reported as done); "busy" (another scheduler holds the lock)
    state: str
    report: PurgeReport | None = None
    error_class: str | None = None
    backlog: bool = False  # the database returned a full batch: continue soon after the cursor
    failed_this_cycle: int = 0


class RetentionScheduler:
    def __init__(
        self,
        settings: Settings,
        *,
        store: AudioStore | None = None,
        clock: Clock = utc_now,
        purge: PurgeFn = purge_expired_audio,
        connect_fn: ConnectFn = connect_existing,
        max_recordings: int = MAX_RECORDINGS_PER_CYCLE,
    ) -> None:
        if max_recordings < 1:
            raise ValueError("max_recordings must be positive")
        self._settings = settings
        self._interval = retention_interval_seconds(settings)
        self._store = store if store is not None else AudioStore(settings.audio_dir)
        self._clock = clock
        self._purge = purge
        self._connect = connect_fn
        self._max_recordings = max_recordings
        self.consecutive_failures = 0
        self.last_success_ms: int | None = None
        self.cycles = 0
        # Rotation cursor over (audio_expires_at_ms, id); None starts at the earliest deadline.
        self._cursor: BatchKey | None = None
        self._failing: dict[str, None] = {}  # insertion-ordered set of recording ids

    @property
    def interval_seconds(self) -> float:
        return self._interval

    # --- one cycle -----------------------------------------------------------------------------

    @property
    def failing_recordings(self) -> int:
        """Expired, unpurged recordings whose audio deletion failed on their latest attempt."""
        return len(self._failing)

    def run_cycle(self) -> CycleResult:
        self.cycles += 1
        attempt_ms = to_ms(self._clock())
        try:
            # Before the lock: an uninitialized or linked archive gets no lock or status file either.
            _check_preconditions(self._settings)
        except (RetentionPreconditionError, OSError) as exc:
            result = CycleResult("failed", error_class=type(exc).__name__)
            self._record(result, attempt_ms, write_status=False)
            return result
        try:
            lock_fd = _try_lock(self._settings.data_dir / LOCK_FILE_NAME)
        except OSError as exc:
            result = CycleResult("failed", error_class=type(exc).__name__)
            self._record(result, attempt_ms)  # no lock to hold; the status write is still atomic
            return result
        if lock_fd is None:
            logger.info("retention cycle skipped: another retention scheduler holds the lock")
            return CycleResult("busy")
        try:
            result = self._locked_cycle(attempt_ms)
            self._record(result, attempt_ms)  # status written under the same lock as the cycle
        finally:
            os.close(lock_fd)  # releases the flock
        return result

    def _locked_cycle(self, attempt_ms: int) -> CycleResult:
        progress = BatchProgress()
        try:
            _check_preconditions(self._settings)
            conn = self._connect(self._settings.db_path)
            try:
                _check_schema(conn)
                report = self._purge(
                    conn, self._store, attempt_ms,
                    max_recordings=self._max_recordings, after=self._cursor, progress=progress,
                )
                self._update_failing(conn, progress)
            finally:
                conn.close()
        except Exception as exc:  # noqa: BLE001 - fail the cycle closed, retry later
            return CycleResult("failed", error_class=type(exc).__name__)
        # Backlog means the database returned a full batch, not that a full batch succeeded: a batch of
        # permanently failing rows still advances the cursor, so later recordings get their turn.
        full = progress.selected >= self._max_recordings
        self._cursor = progress.last_key if full else None  # a short batch wraps to the earliest deadline
        state = "degraded" if self._failing or progress.failed_ids else "ok"
        return CycleResult(state, report=report, backlog=full, failed_this_cycle=len(progress.failed_ids))

    def _update_failing(self, conn: sqlite3.Connection, progress: BatchProgress) -> None:
        for recording_id in progress.completed_ids:
            self._failing.pop(recording_id, None)
        for recording_id in progress.failed_ids:
            if recording_id in self._failing or len(self._failing) < MAX_TRACKED_FAILURES:
                self._failing[recording_id] = None
        # Forget recordings purged elsewhere (manual purge, admin route) since they last failed here.
        ids = list(self._failing)
        for start in range(0, len(ids), _IN_BATCH):
            batch = ids[start : start + _IN_BATCH]
            placeholders = ",".join("?" * len(batch))
            pending = {
                row[0]
                for row in conn.execute(
                    f"SELECT id FROM recordings WHERE audio_purged_at_ms IS NULL AND id IN ({placeholders})", batch
                )
            }
            for recording_id in batch:
                if recording_id not in pending:
                    self._failing.pop(recording_id, None)

    def _record(self, result: CycleResult, attempt_ms: int, *, write_status: bool = True) -> None:
        if result.state in ("ok", "degraded"):
            # The cycle ran to completion; per-recording deletion failures are reported separately.
            self.consecutive_failures = 0
            self.last_success_ms = attempt_ms
            report = result.report
            assert report is not None
            log = logger.info if result.state == "ok" else logger.warning
            log(
                "retention cycle %s: %d recordings purged, %d files deleted, %d stale uploads removed, "
                "%d recordings failed deletion this cycle, %d failing overall%s",
                result.state, report.recordings_purged, report.files_deleted, report.stale_incoming_removed,
                result.failed_this_cycle, len(self._failing),
                " (more expired recordings pending)" if result.backlog else "",
            )
        else:
            self.consecutive_failures += 1
            logger.warning(
                "retention cycle failed (%s); consecutive failures %d, retrying in %.0fs",
                result.error_class, self.consecutive_failures, self.next_delay_seconds(result),
            )
        if not write_status:
            return
        try:
            self._write_status(result, attempt_ms)
        except OSError as exc:
            logger.warning("could not write the retention status (%s)", type(exc).__name__)

    # --- scheduling ----------------------------------------------------------------------------

    def next_delay_seconds(self, result: CycleResult) -> float:
        if result.state in ("ok", "degraded"):
            # Failing recordings are retried when the cursor wraps, at the regular interval at the
            # latest; a batch of permanent failures cannot make the loop spin faster than that.
            return min(BACKLOG_DELAY_SECONDS, self._interval) if result.backlog else self._interval
        if result.state == "busy":
            return min(RETRY_BASE_SECONDS, self._interval)
        exponent = min(max(self.consecutive_failures, 1) - 1, 16)
        return min(RETRY_BASE_SECONDS * (2**exponent), self._interval)

    def run_forever(self, stop: threading.Event, *, wait: Callable[[float], object] | None = None) -> None:
        """Startup purge immediately, then periodic cycles until `stop` is set (SIGTERM/SIGINT).

        A running cycle is finished (it is bounded) before stopping; waits are interrupted at once.
        """
        sleep = wait if wait is not None else stop.wait
        logger.info(
            "retention scheduler started: startup purge now, then every %.0fs (at most %d recordings per cycle)",
            self._interval, self._max_recordings,
        )
        while not stop.is_set():
            result = self.run_cycle()
            if stop.is_set():
                break
            sleep(self.next_delay_seconds(result))
        logger.info("retention scheduler stopped")

    # --- status file ---------------------------------------------------------------------------

    def _write_status(self, result: CycleResult, attempt_ms: int) -> None:
        status: dict[str, Any] = {
            "state": result.state,
            "last_attempt_ms": attempt_ms,
            "last_success_ms": self.last_success_ms,
            "consecutive_failures": self.consecutive_failures,
            "last_error_class": result.error_class,
            "interval_seconds": self._interval,
            "next_attempt_ms": attempt_ms + int(self.next_delay_seconds(result) * 1000),
            "last_report": asdict(result.report) if result.report is not None else None,
            "recordings_failed_last_cycle": result.failed_this_cycle,
            "recordings_with_deletion_failures": len(self._failing),
        }
        _atomic_write_json(self._settings.data_dir / STATUS_FILE_NAME, status)


def _check_preconditions(settings: Settings) -> None:
    try:
        data_mode = os.lstat(settings.data_dir).st_mode
    except FileNotFoundError as exc:
        raise RetentionPreconditionError("data directory is missing") from exc
    if not stat.S_ISDIR(data_mode):  # never place the lock or status file through a link
        raise RetentionPreconditionError("data directory is a link or not a directory")
    try:
        db_mode = os.lstat(settings.db_path).st_mode
    except FileNotFoundError as exc:
        raise RetentionPreconditionError("database file is missing") from exc
    if not stat.S_ISREG(db_mode):  # lstat: a link to a database elsewhere is refused
        raise RetentionPreconditionError("database is a link or not a regular file")
    audio = settings.audio_dir
    try:
        # The root may be a link (documented in AudioStore); it must lead to a real directory.
        root_mode = os.stat(audio).st_mode
    except FileNotFoundError as exc:
        raise RetentionPreconditionError("audio directory is missing") from exc
    if not stat.S_ISDIR(root_mode):
        raise RetentionPreconditionError("audio root is not a directory")
    root = audio.resolve()
    data = settings.data_dir.resolve()
    if root == Path(root.anchor) or root == data or root in data.parents:
        # e.g. a link to / or to a parent of the data directory: not a dedicated audio root.
        raise RetentionPreconditionError("audio root is not a dedicated directory")
    for directory in (audio / "originals", audio / "chunks"):
        try:
            mode = os.lstat(directory).st_mode
        except FileNotFoundError as exc:
            raise RetentionPreconditionError("audio directory is missing") from exc
        if not stat.S_ISDIR(mode):
            raise RetentionPreconditionError("audio directory is a link or not a directory")

def _check_schema(conn: sqlite3.Connection) -> None:
    row = conn.execute("SELECT version FROM schema_meta").fetchone()
    if row is None or row[0] != SCHEMA_VERSION:
        raise RetentionPreconditionError("unexpected database schema version")


def _try_lock(path: Path) -> int | None:
    """Returns an fd holding an exclusive flock, or None if another process holds it."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    return fd


def _atomic_write_json(path: Path, document: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(document, out, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def check_status(settings: Settings, now_ms: int) -> tuple[bool, dict[str, Any]]:
    """Lightweight liveness check for a healthcheck: a successful cycle happened recently enough.

    Returns (healthy, summary). The summary holds only state, counts and ages, never paths.
    """
    interval = retention_interval_seconds(settings)
    max_age_ms = int((CHECK_STALE_INTERVALS * interval + CHECK_GRACE_SECONDS) * 1000)
    try:
        _check_preconditions(settings)
    except (RetentionPreconditionError, OSError):
        return False, {"healthy": False, "reason": "archive_unavailable"}
    path = settings.data_dir / STATUS_FILE_NAME
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise ValueError("status is not a regular file")
            raw = f.read(MAX_STATUS_BYTES + 1)
        if len(raw) > MAX_STATUS_BYTES:
            raise ValueError("status too large")
        status = json.loads(raw.decode("utf-8"))
        if not isinstance(status, dict):
            raise ValueError("status is not an object")
    except FileNotFoundError:
        return False, {"healthy": False, "reason": "no_status_yet"}
    except (OSError, ValueError) as exc:
        return False, {"healthy": False, "reason": "status_unreadable", "error_class": type(exc).__name__}
    last_success = _count(status.get("last_success_ms"))
    age_ms = now_ms - last_success if last_success is not None else None
    deletion_failures = _count(status.get("recordings_with_deletion_failures"))
    failed_last_cycle = _count(status.get("recordings_failed_last_cycle"))
    failures = _count(status.get("consecutive_failures"))
    state = status.get("state") if status.get("state") in ("ok", "degraded", "failed") else None
    # Healthy only on positive evidence: the latest cycle completed ("ok"; a failed or degraded latest
    # cycle is unhealthy at once), recently enough, and every failure counter is valid and zero.
    healthy = (
        state == "ok"
        and age_ms is not None and 0 <= age_ms <= max_age_ms
        and failures == 0 and deletion_failures == 0 and failed_last_cycle == 0
    )
    error_class = status.get("last_error_class")
    summary = {
        "healthy": healthy,
        "state": state,
        "recordings_with_deletion_failures": deletion_failures,
        "last_success_age_seconds": round(age_ms / 1000) if age_ms is not None else None,
        "max_age_seconds": round(max_age_ms / 1000),
        "consecutive_failures": failures,
        "last_error_class": error_class if isinstance(error_class, str) and error_class.isidentifier() else None,
    }
    return healthy, summary


def _count(value: object) -> int | None:
    """A non-negative integer from the status document, or None if it is missing or invalid."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None
