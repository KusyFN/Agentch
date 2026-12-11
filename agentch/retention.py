"""Audio retention: originals and every derivative are deleted at audio_expires_at_ms.

Only audio is purged. Segments, speaker labels, task candidates, usage events
and recording provenance stay searchable. Files are deleted before the DB rows
are marked, so a crash in between leaves the recording eligible for the next
purge run (deleting an already-missing file is a no-op).
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass

from agentch.db import transaction
from agentch.jobs import AUDIO_EXPIRED_REASON, mark_job_failed
from agentch.storage import AudioStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PurgeReport:
    recordings_purged: int
    files_deleted: int
    stale_incoming_removed: int


def purge_expired_audio(conn: sqlite3.Connection, store: AudioStore, now_ms: int) -> PurgeReport:
    expired_ids = [
        row["id"]
        for row in conn.execute(
            """SELECT id FROM recordings
               WHERE audio_purged_at_ms IS NULL AND audio_expires_at_ms <= ?
               ORDER BY audio_expires_at_ms""",
            (now_ms,),
        )
    ]
    files_deleted = 0
    for recording_id in expired_ids:
        files = conn.execute(
            "SELECT relative_path FROM audio_files WHERE recording_id = ? AND deleted_at_ms IS NULL",
            (recording_id,),
        ).fetchall()
        for file_row in files:
            store.delete_file(file_row["relative_path"])
        # Also removes chunk files an interrupted worker wrote but never registered.
        store.delete_chunk_dir(recording_id)
        files_deleted += len(files)
        with transaction(conn):
            conn.execute(
                "UPDATE audio_files SET deleted_at_ms = ? WHERE recording_id = ? AND deleted_at_ms IS NULL",
                (now_ms, recording_id),
            )
            conn.execute("UPDATE recordings SET audio_purged_at_ms = ? WHERE id = ?", (now_ms, recording_id))
            unfinished_jobs = conn.execute(
                "SELECT id FROM jobs WHERE recording_id = ? AND status IN ('queued', 'running')",
                (recording_id,),
            ).fetchall()
            for job in unfinished_jobs:
                mark_job_failed(conn, job["id"], recording_id, AUDIO_EXPIRED_REASON, now_ms)
        logger.info("purged audio for recording %s (%d files)", recording_id, len(files))
    stale_removed = store.sweep_incoming()
    return PurgeReport(
        recordings_purged=len(expired_ids), files_deleted=files_deleted, stale_incoming_removed=stale_removed
    )
