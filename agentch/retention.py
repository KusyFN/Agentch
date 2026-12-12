"""Audio retention: originals and every derivative are deleted at audio_expires_at_ms.

Only audio is purged. Segments, speaker labels, task candidates, usage events
and recording provenance stay searchable.

Failure model (see docs/retention-operations.md):
- Each registered file is unlinked first and its audio_files row is marked
  deleted right after, so a partially deleted recording is resumed, not
  recounted, by the next run. Deleting an already-missing file is a no-op.
- A recording is marked purged only after every registered file and its chunk
  directory are gone. Any OSError leaves it unpurged (eligible next run) and
  is logged by recording id and error class only, never by path.
- One recording's failure never stops the others or the incoming sweep.
- Expired jobs are failed even when deletion failed: the audio is expired
  regardless, and the worker independently refuses expired recordings.
- Chunk directories (or late audio_files rows) that reappear for an already
  purged recording, e.g. written by a worker that lost a race with the purge,
  are removed on later runs. Only chunk directory names that match a purged
  recording id are touched.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field

from agentch.db import transaction
from agentch.jobs import AUDIO_EXPIRED_REASON, mark_job_failed
from agentch.storage import AudioStore

logger = logging.getLogger(__name__)

_IN_BATCH = 500


@dataclass(frozen=True)
class PurgeReport:
    recordings_purged: int
    files_deleted: int
    stale_incoming_removed: int


def _delete_registered_files(conn: sqlite3.Connection, store: AudioStore, recording_id: str, now_ms: int) -> tuple[int, bool]:
    """Deletes live audio_files of a recording; returns (rows newly marked deleted, all succeeded)."""
    rows = conn.execute(
        "SELECT id, relative_path FROM audio_files WHERE recording_id = ? AND deleted_at_ms IS NULL ORDER BY id",
        (recording_id,),
    ).fetchall()
    deleted = 0
    complete = True
    for row in rows:
        try:
            store.delete_file(row["relative_path"])
        except (OSError, ValueError) as exc:  # ValueError covers StoragePathError
            complete = False
            logger.warning("could not delete an audio file of recording %s (%s); will retry", recording_id,
                           type(exc).__name__)
            continue
        with transaction(conn):
            cursor = conn.execute(
                "UPDATE audio_files SET deleted_at_ms = ? WHERE id = ? AND deleted_at_ms IS NULL", (now_ms, row["id"])
            )
        # Counts only rows this run marked, so an overlapping manual/worker purge is not double counted.
        deleted += cursor.rowcount
    return deleted, complete


def _delete_chunk_dir(store: AudioStore, recording_id: str) -> bool:
    try:
        store.delete_chunk_dir(recording_id)
    except (OSError, ValueError) as exc:
        logger.warning("could not delete chunk directory of recording %s (%s); will retry", recording_id,
                       type(exc).__name__)
        return False
    return True


def _purge_one(
    conn: sqlite3.Connection, store: AudioStore, recording_id: str, now_ms: int
) -> tuple[int, bool, bool]:
    """Returns (files newly marked deleted, whether this run marked the recording purged, all deletions succeeded)."""
    deleted, complete = _delete_registered_files(conn, store, recording_id, now_ms)
    # Also removes chunk files an interrupted worker wrote but never registered.
    complete = _delete_chunk_dir(store, recording_id) and complete
    newly_purged = False
    with transaction(conn):
        # Expired audio: its pass-1 analysis checkpoint goes too, even if a file deletion failed.
        conn.execute("DELETE FROM streaming_analysis_checkpoints WHERE recording_id = ?", (recording_id,))
        # Expired audio: so are the digests of its chunks (schema 19), even if a file deletion failed this run.
        conn.execute("DELETE FROM chunk_block_commitments WHERE recording_id = ?", (recording_id,))
        if complete:
            newly_purged = conn.execute(
                "UPDATE recordings SET audio_purged_at_ms = ? WHERE id = ? AND audio_purged_at_ms IS NULL",
                (now_ms, recording_id),
            ).rowcount == 1
        unfinished_jobs = conn.execute(
            "SELECT id FROM jobs WHERE recording_id = ? AND status IN ('queued', 'running')", (recording_id,)
        ).fetchall()
        for job in unfinished_jobs:
            mark_job_failed(conn, job["id"], recording_id, AUDIO_EXPIRED_REASON, now_ms)
    return deleted, newly_purged, complete


def _clean_purged_stragglers(conn: sqlite3.Connection, store: AudioStore, now_ms: int) -> int:
    """Removes audio that reappeared for already purged recordings. Returns registered files deleted."""
    # Pass-1 checkpoints need no sweep here: the schema 11 triggers drop them on purge, expiry
    # shortening, original deletion and erasure, and _purge_one drops them for every expired recording.
    deleted = 0
    late_rows = conn.execute(
        """SELECT DISTINCT f.recording_id FROM audio_files f JOIN recordings r ON r.id = f.recording_id
           WHERE f.deleted_at_ms IS NULL AND r.audio_purged_at_ms IS NOT NULL"""
    ).fetchall()
    for row in late_rows:
        deleted += _delete_registered_files(conn, store, row["recording_id"], now_ms)[0]
    try:
        names = store.chunk_dir_names()
    except OSError as exc:
        logger.warning("could not list chunk directories (%s); will retry", type(exc).__name__)
        names = []
    # Batched so a large chunks/ never exceeds SQLite's bound-parameter limit (999 on old builds).
    for start in range(0, len(names), _IN_BATCH):
        batch = names[start : start + _IN_BATCH]
        placeholders = ",".join("?" * len(batch))
        purged = conn.execute(
            f"SELECT id FROM recordings WHERE audio_purged_at_ms IS NOT NULL AND id IN ({placeholders})", batch
        ).fetchall()
        for row in purged:
            _delete_chunk_dir(store, row["id"])
    return deleted


BatchKey = tuple[int, str]  # (audio_expires_at_ms, recording id): the stable selection order


@dataclass
class BatchProgress:
    """Filled by a bounded purge run; lets a scheduler rotate past rows that keep failing.

    selected: expired recordings the database returned for this batch (the LIMIT applies to these,
    not to successes). last_key: key of the last selected row, the cursor for the next batch.
    failed_ids: selected recordings whose file or chunk-directory deletion failed this run.
    completed_ids: selected recordings with no live audio left (purged by this or another run).
    """

    selected: int = 0
    last_key: BatchKey | None = None
    failed_ids: list[str] = field(default_factory=list)
    completed_ids: list[str] = field(default_factory=list)


def purge_expired_audio(
    conn: sqlite3.Connection,
    store: AudioStore,
    now_ms: int,
    *,
    max_recordings: int | None = None,
    after: BatchKey | None = None,
    progress: BatchProgress | None = None,
) -> PurgeReport:
    """Purges expired audio. max_recordings bounds one run (oldest deadlines first); None = all.

    after (scheduler only) starts the batch strictly after that (deadline, id) key, so rows that keep
    failing cannot occupy every bounded batch. progress, if given, receives per-batch outcomes.
    Without them the selection is unchanged (earliest deadlines first, from the beginning).
    """
    query = """SELECT id, audio_expires_at_ms FROM recordings
               WHERE audio_purged_at_ms IS NULL AND audio_expires_at_ms <= ?"""
    params: list[object] = [now_ms]
    if after is not None:
        query += " AND (audio_expires_at_ms > ? OR (audio_expires_at_ms = ? AND id > ?))"
        params += [after[0], after[0], after[1]]
    query += " ORDER BY audio_expires_at_ms, id"
    if max_recordings is not None:
        if max_recordings < 1:
            raise ValueError("max_recordings must be positive")
        query += " LIMIT ?"
        params.append(max_recordings)
    expired = [(row["id"], row["audio_expires_at_ms"]) for row in conn.execute(query, params)]
    if progress is not None:
        progress.selected = len(expired)
        progress.last_key = (expired[-1][1], expired[-1][0]) if expired else None
    files_deleted = 0
    recordings_purged = 0
    for recording_id, _ in expired:
        deleted, newly_purged, complete = _purge_one(conn, store, recording_id, now_ms)
        files_deleted += deleted
        if progress is not None:
            (progress.completed_ids if complete else progress.failed_ids).append(recording_id)
        if newly_purged:
            recordings_purged += 1
            logger.info("purged audio for recording %s (%d files this run)", recording_id, deleted)
    files_deleted += _clean_purged_stragglers(conn, store, now_ms)
    stale_removed = store.sweep_incoming()
    return PurgeReport(
        recordings_purged=recordings_purged, files_deleted=files_deleted, stale_incoming_removed=stale_removed
    )
