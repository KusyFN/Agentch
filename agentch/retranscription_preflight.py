"""Read-only preflight for a possible future second transcription of a recording (FR-03.4, first slice).

This module only reports. It never enqueues, retries or resets a job, never calls a provider, never
opens or reads audio bytes, and never changes a recording, segment, revision or task. Agentch has no
re-transcription execution path; ``execution_supported`` is always False, also when no blocker is
found. An empty blocker list describes one snapshot only and authorizes nothing: any later action
would have to re-check everything itself.

Database facts come from one read snapshot (the caller wraps the call in ``db.read_snapshot``). The
storage check is metadata only (``lstat`` of each path component, the file mode, size and an access
bit), never follows a link below the audio root, creates nothing, and is not atomic with the snapshot.
"""

from __future__ import annotations

import os
import re
import sqlite3
import stat
from typing import Any

from agentch.intake import ALLOWED_EXTENSIONS
from agentch.storage import AudioStore, StoragePathError
from agentch.timeutil import iso_from_ms

# Fixed order: blockers are always reported in this order, each at most once.
BLOCKER_CODES = (
    "recording_not_transcribed",
    "job_missing",
    "job_not_succeeded",
    "provider_call_uncertain",
    "transcript_erased",
    "segment_erased",
    "audio_purged",
    "audio_expired",
    "original_metadata_missing",
    "original_audio_missing",
    "original_audio_conflict",
    "original_audio_path_unsafe",
    "original_audio_file_missing",
    "original_audio_size_mismatch",
    "original_audio_unreadable",
)

NOTICE = (
    "Preflight snapshot only. Agentch cannot run a second transcription; this result starts nothing, "
    "reserves nothing and grants no permission. Facts may change at any time and must be checked again."
)


class RecordingNotFound(Exception):
    pass


def _expected_original_path(recording_id: str, relative_path: str) -> bool:
    match = re.fullmatch(r"originals/" + re.escape(recording_id) + r"(\.[a-z0-9]{1,8})", relative_path)
    return match is not None and (match.group(1) in ALLOWED_EXTENSIONS or match.group(1) == ".bin")


def _storage_blockers(store: AudioStore, recording_id: str, relative_path: str, byte_size: int) -> list[str]:
    """Metadata-only check of one stored original. Never opens the file and never follows a link."""
    if not _expected_original_path(recording_id, relative_path):
        return ["original_audio_path_unsafe"]
    try:
        path = store._deletion_path(relative_path)  # lexical; raises when a directory component is a link
    except StoragePathError:
        return ["original_audio_path_unsafe"]
    except (OSError, RuntimeError):  # Path.resolve() of a looping audio root raises RuntimeError before 3.13
        return ["original_audio_unreadable"]
    if path is None:
        return ["original_audio_file_missing"]
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return ["original_audio_file_missing"]
    except OSError:
        return ["original_audio_unreadable"]
    if stat.S_ISLNK(info.st_mode):
        return ["original_audio_path_unsafe"]
    if not stat.S_ISREG(info.st_mode):
        return ["original_audio_unreadable"]
    blockers = []
    if info.st_size != byte_size:
        blockers.append("original_audio_size_mismatch")
    if not os.access(path, os.R_OK):
        blockers.append("original_audio_unreadable")
    return blockers


def _count(conn: sqlite3.Connection, sql: str, recording_id: str) -> int:
    return int(conn.execute(sql, (recording_id,)).fetchone()[0])


def build(conn: sqlite3.Connection, store: AudioStore, recording_id: str, now_ms: int) -> dict[str, Any]:
    """Returns the preflight view. Raises RecordingNotFound. Must run inside one read snapshot."""
    recording = conn.execute(
        """SELECT status, byte_size, duration_ms, speech_ms, audio_expires_at_ms, audio_purged_at_ms
           FROM recordings WHERE id = ?""",
        (recording_id,),
    ).fetchone()
    if recording is None:
        raise RecordingNotFound(recording_id)
    found: set[str] = set()

    if recording["status"] != "transcribed":
        found.add("recording_not_transcribed")
    job = conn.execute(
        "SELECT status, inflight_chunk_id FROM jobs WHERE recording_id = ?", (recording_id,)
    ).fetchone()
    if job is None:
        found.add("job_missing")
    else:
        if job["status"] != "succeeded":
            found.add("job_not_succeeded")
        if job["inflight_chunk_id"] is not None:
            found.add("provider_call_uncertain")
    if conn.execute("SELECT 1 FROM transcript_erasures WHERE recording_id = ?", (recording_id,)).fetchone():
        found.add("transcript_erased")
    if conn.execute("SELECT 1 FROM segment_erasures WHERE recording_id = ? LIMIT 1", (recording_id,)).fetchone():
        found.add("segment_erased")

    expires_at_ms = recording["audio_expires_at_ms"]
    audio_gone = recording["audio_purged_at_ms"] is not None or expires_at_ms <= now_ms
    if recording["audio_purged_at_ms"] is not None:
        found.add("audio_purged")
    if expires_at_ms <= now_ms:  # same boundary as the worker: expired at the deadline itself
        found.add("audio_expired")

    byte_size = recording["byte_size"]
    if recording["duration_ms"] is None or byte_size is None or byte_size <= 0:
        found.add("original_metadata_missing")
    originals = conn.execute(
        """SELECT relative_path, byte_size, expires_at_ms FROM audio_files
           WHERE recording_id = ? AND kind = 'original' AND deleted_at_ms IS NULL ORDER BY id LIMIT 2""",  # only zero/one/several matters
        (recording_id,),
    ).fetchall()
    if not originals:
        found.add("original_audio_missing")
    elif len(originals) > 1 or originals[0]["byte_size"] != byte_size or originals[0]["expires_at_ms"] != expires_at_ms:
        found.add("original_audio_conflict")
    elif not audio_gone and "original_metadata_missing" not in found:
        # Storage is inspected only for one consistent, retained original row.
        found.update(_storage_blockers(store, recording_id, originals[0]["relative_path"], byte_size))

    blockers = [code for code in BLOCKER_CODES if code in found]
    return {
        "recording_id": recording_id,
        "kind": "retranscription_preflight",
        "execution_supported": False,
        "preconditions_met": not blockers,
        "blockers": blockers,
        "checked_at": iso_from_ms(now_ms),
        "audio_expires_at": iso_from_ms(expires_at_ms),
        "recheck_required": True,
        "cost_estimate": None,
        "preserved": {
            "original_duration_ms": recording["duration_ms"],
            "speech_duration_ms": recording["speech_ms"],
            "segments": _count(conn, "SELECT COUNT(*) FROM segments WHERE recording_id = ?", recording_id),
            "revised_segments": _count(
                conn, "SELECT COUNT(DISTINCT segment_id) FROM segment_revisions WHERE recording_id = ?", recording_id
            ),
            "revision_events": _count(
                conn, "SELECT COUNT(*) FROM segment_revisions WHERE recording_id = ?", recording_id
            ),
            "task_candidates": _count(
                conn, "SELECT COUNT(*) FROM task_candidates WHERE recording_id = ?", recording_id
            ),
            "accepted_tasks": _count(
                conn,
                "SELECT COUNT(*) FROM task_candidates WHERE recording_id = ? AND review_state = 'accepted'",
                recording_id,
            ),
        },
        "notice": NOTICE,
    }
