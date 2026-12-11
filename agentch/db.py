"""SQLite schema and connection helpers.

Connections run in autocommit mode; every multi-statement change uses
transaction(), which takes the write lock up front (BEGIN IMMEDIATE) so the API
and worker processes never interleave partial updates.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 9

# Version 1 -> 2 adds lease ownership fencing to jobs. Existing running jobs get
# generation 0 and no in-flight marker; their old worker is fenced out once a new
# claim increments the generation.
_MIGRATION_1_TO_2 = (
    "ALTER TABLE jobs ADD COLUMN lease_generation INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE jobs ADD COLUMN inflight_chunk_id INTEGER",
)

# Version 2 -> 3 adds operator-recorded completion to task candidates. Existing
# rows get NULL (open), so every task keeps its review state, citation and due date.
_MIGRATION_2_TO_3 = (
    "ALTER TABLE task_candidates ADD COLUMN completed_at_ms INTEGER",
    "ALTER TABLE task_candidates ADD COLUMN completion_note TEXT",
)

# Version 3 -> 4 records how a recording-date-dependent due date was anchored. Existing
# rows get NULL ("legacy: anchored on the recording start date"); no stored value is
# changed. Legacy relative dates leave the follow-up queue until the separate
# `agentch recheck-due-dates` command re-derives them per chunk (see docs/operations.md).
_MIGRATION_3_TO_4 = (
    "ALTER TABLE task_candidates ADD COLUMN due_date_reference TEXT",
)

# Version 4 -> 5 gives every recording-local speaker slot a stable opaque id and an
# operator-set "this is the recording owner (self)" marker. Existing slots get a fresh
# random id and is_self = 0, so no existing speaker becomes self. Labels, names, segment
# assignments and task owner labels are not touched.
_MIGRATION_4_TO_5 = (
    "ALTER TABLE recording_speakers ADD COLUMN speaker_id TEXT",
    "ALTER TABLE recording_speakers ADD COLUMN is_self INTEGER NOT NULL DEFAULT 0 CHECK (is_self IN (0, 1))",
)
# Also run on every start, so a slot can never be left without an id.
_BACKFILL_SPEAKER_IDS = (
    "UPDATE recording_speakers SET speaker_id = 'spk_' || lower(hex(randomblob(16))) WHERE speaker_id IS NULL"
)

# Version 5 -> 6 adds the append-only segment_revisions history (admin transcript
# corrections) and triggers that keep it and the transcribed segment text immutable, plus
# task_candidates.review_evidence_version: the source segment's latest revision version a
# human observed at the last explicit review. Existing rows get NULL ("reviewed before any
# revision existed"), which stays valid while the segment has no revisions, because no
# archive before 6 can hold one. No existing value is changed; the table and triggers
# are created by SCHEMA.
_MIGRATION_5_TO_6 = (
    "ALTER TABLE task_candidates ADD COLUMN review_evidence_version INTEGER",
)

# Version 6 -> 7 adds an explicit, separately validated source recording end and the stored
# retention basis decided at intake. Existing rows get NULL for all four columns: no source end
# ("derived from start + measured duration" as before) and a legacy retention basis that views
# still derive from start/receipt exactly as schema 6 did. No existing value, expiry or audio file
# deadline is changed.
_MIGRATION_6_TO_7 = (
    "ALTER TABLE recordings ADD COLUMN client_recorded_end_at TEXT",
    "ALTER TABLE recordings ADD COLUMN recorded_end_basis TEXT",
    "ALTER TABLE recordings ADD COLUMN source_end_at_ms INTEGER",
    "ALTER TABLE recordings ADD COLUMN retention_basis TEXT",
)

# Version 7 -> 8 adds admin recording clock corrections (FR-01.3). Existing recordings get
# clock_revision 0 and NULL effective-clock columns ("no correction; the ingest clock is in force"),
# and existing tasks get due_clock_revision 0, which equals their recording's revision, so no
# due date, follow-up, expiry or view changes. The history table and the trigger that keeps the
# ingest clock immutable are created by SCHEMA.
_MIGRATION_7_TO_8_RECORDINGS = (
    "ALTER TABLE recordings ADD COLUMN clock_revision INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE recordings ADD COLUMN clock_start_at_ms INTEGER",
    "ALTER TABLE recordings ADD COLUMN clock_start_input TEXT",
    "ALTER TABLE recordings ADD COLUMN clock_end_at_ms INTEGER",
    "ALTER TABLE recordings ADD COLUMN audio_expiry_clock_revision INTEGER",
)
_MIGRATION_7_TO_8_TASKS = (
    "ALTER TABLE task_candidates ADD COLUMN due_clock_revision INTEGER NOT NULL DEFAULT 0",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS api_tokens (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    scope TEXT NOT NULL CHECK (scope IN ('ingest', 'read', 'admin')),
    token_sha256 TEXT NOT NULL UNIQUE,
    created_at_ms INTEGER NOT NULL,
    revoked_at_ms INTEGER
);

CREATE TABLE IF NOT EXISTS recordings (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL CHECK (source IN ('auday', 'manual')),
    ingest_token_id INTEGER NOT NULL REFERENCES api_tokens(id),
    -- Client-supplied Idempotency-Key; NULL when the client sent none (content hash dedupe applies).
    idempotency_key TEXT UNIQUE,
    content_sha256 TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    original_filename TEXT,
    client_model TEXT,
    -- Raw recorded_at value as sent by the client, kept for provenance even when untrusted.
    client_recorded_at TEXT,
    recorded_at_trusted INTEGER NOT NULL CHECK (recorded_at_trusted IN (0, 1)),
    recorded_at_basis TEXT NOT NULL,
    -- Trusted device recording time, otherwise the server receive time.
    occurred_at_ms INTEGER NOT NULL,
    received_at_ms INTEGER NOT NULL,
    audio_expires_at_ms INTEGER NOT NULL,
    audio_purged_at_ms INTEGER,
    duration_ms INTEGER,
    speech_ms INTEGER,
    status TEXT NOT NULL CHECK (status IN ('queued', 'processing', 'transcribed', 'failed')),
    failure_reason TEXT,
    diarization_status TEXT NOT NULL DEFAULT 'not_attempted'
        CHECK (diarization_status IN ('not_attempted', 'completed', 'failed')),
    transcription_provider TEXT,
    transcription_model TEXT,
    transcribed_at_ms INTEGER,
    -- Schema 7. Raw recorded_end_at as sent (provenance, even when untrusted); NULL when none.
    client_recorded_end_at TEXT,
    -- Intake decision on recorded_end_at; NULL when none was sent (or row predates schema 7).
    recorded_end_basis TEXT,
    -- Trusted explicit source end; set only when recorded_end_basis = 'client_recorded_end_at'.
    -- Never the receipt time.
    source_end_at_ms INTEGER,
    -- How audio_expires_at_ms was anchored at intake: 'source_end', 'source_end_capped_at_receipt',
    -- 'source_start' or 'server_received_at_fallback'. NULL for rows created before schema 7.
    retention_basis TEXT,
    -- Schema 8. Latest recording_clock_revisions.revision (0 = never corrected).
    clock_revision INTEGER NOT NULL DEFAULT 0,
    -- Effective admin-corrected clock in force (NULL = no correction; the ingest clock above
    -- applies). The ingest columns occurred_at_ms, recorded_at_trusted, client_recorded_at,
    -- recorded_at_basis, received_at_ms and the source end columns never change.
    clock_start_at_ms INTEGER,
    -- Raw corrected start as entered (only for its UTC offset).
    clock_start_input TEXT,
    -- Explicit admin-corrected end, or NULL (end then derived from corrected start + duration).
    clock_end_at_ms INTEGER,
    -- Clock revision that last shortened audio_expires_at_ms; NULL when never shortened.
    audio_expiry_clock_revision INTEGER
);
CREATE INDEX IF NOT EXISTS recordings_content ON recordings(content_sha256);
CREATE INDEX IF NOT EXISTS recordings_occurred ON recordings(occurred_at_ms);
CREATE INDEX IF NOT EXISTS recordings_audio_expiry ON recordings(audio_expires_at_ms)
    WHERE audio_purged_at_ms IS NULL;

CREATE TABLE IF NOT EXISTS audio_files (
    id INTEGER PRIMARY KEY,
    recording_id TEXT NOT NULL REFERENCES recordings(id),
    kind TEXT NOT NULL CHECK (kind IN ('original', 'chunk')),
    relative_path TEXT NOT NULL UNIQUE,
    byte_size INTEGER NOT NULL,
    created_at_ms INTEGER NOT NULL,
    -- Always equal to the owning recording's audio_expires_at_ms.
    expires_at_ms INTEGER NOT NULL,
    deleted_at_ms INTEGER
);
CREATE INDEX IF NOT EXISTS audio_files_recording ON audio_files(recording_id);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    recording_id TEXT NOT NULL REFERENCES recordings(id),
    chunk_index INTEGER NOT NULL,
    -- Offsets in the ORIGINAL recording timeline, not the chunk timeline.
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL CHECK (end_ms > start_ms),
    audio_file_id INTEGER NOT NULL REFERENCES audio_files(id),
    status TEXT NOT NULL CHECK (status IN ('pending', 'transcribed')),
    transcribed_at_ms INTEGER,
    UNIQUE (recording_id, chunk_index)
);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    recording_id TEXT NOT NULL UNIQUE REFERENCES recordings(id),
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL,
    next_attempt_at_ms INTEGER NOT NULL,
    lease_expires_at_ms INTEGER,
    -- Incremented on every claim, never reset. A worker owns the job only while
    -- status = 'running' and lease_generation equals the value it claimed.
    lease_generation INTEGER NOT NULL DEFAULT 0,
    -- Chunk whose provider request the owner may have sent and not yet recorded.
    -- A lost worker leaving this set means the call may have been billed.
    inflight_chunk_id INTEGER,
    last_error TEXT,
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(status, next_attempt_at_ms);

CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY,
    recording_id TEXT NOT NULL REFERENCES recordings(id),
    chunk_id INTEGER NOT NULL REFERENCES chunks(id),
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL CHECK (end_ms >= start_ms),
    -- Immutable per-recording label ('A', 'B', ...) or NULL when the speaker is unknown.
    speaker_label TEXT CHECK (speaker_label IS NULL OR speaker_label GLOB '[A-Z]'),
    text TEXT NOT NULL,
    text_norm TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS segments_recording ON segments(recording_id, start_ms);

CREATE TABLE IF NOT EXISTS recording_speakers (
    recording_id TEXT NOT NULL REFERENCES recordings(id),
    label TEXT NOT NULL CHECK (label GLOB '[A-Z]'),
    -- Set only by an admin. NULL means unnamed; names are never inferred.
    display_name TEXT,
    display_name_norm TEXT,
    name_updated_at_ms INTEGER,
    -- Stable opaque id ('spk_' + 32 hex) of this recording-local slot. Independent of
    -- display_name and never shared across recordings; it is not a cross-recording identity
    -- and is not derived from audio (no voiceprint). Always set; see _BACKFILL_SPEAKER_IDS.
    speaker_id TEXT,
    -- 1 only when an admin explicitly marked this slot as the recording owner. At most one
    -- per recording. Never inferred from first-person text, names or audio.
    is_self INTEGER NOT NULL DEFAULT 0 CHECK (is_self IN (0, 1)),
    PRIMARY KEY (recording_id, label)
);
CREATE INDEX IF NOT EXISTS recording_speakers_name ON recording_speakers(display_name_norm);
CREATE UNIQUE INDEX IF NOT EXISTS recording_speakers_speaker_id ON recording_speakers(speaker_id);
CREATE UNIQUE INDEX IF NOT EXISTS recording_speakers_one_self ON recording_speakers(recording_id) WHERE is_self = 1;

CREATE TABLE IF NOT EXISTS usage_events (
    id INTEGER PRIMARY KEY,
    recording_id TEXT NOT NULL REFERENCES recordings(id),
    chunk_id INTEGER REFERENCES chunks(id),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    audio_ms INTEGER NOT NULL,
    request_bytes INTEGER NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('success', 'retryable_error', 'permanent_error')),
    input_tokens INTEGER,
    output_tokens INTEGER,
    created_at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_events_created ON usage_events(created_at_ms);

CREATE TABLE IF NOT EXISTS task_candidates (
    id INTEGER PRIMARY KEY,
    recording_id TEXT NOT NULL REFERENCES recordings(id),
    segment_id INTEGER NOT NULL REFERENCES segments(id),
    text TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('commitment', 'request', 'deadline')),
    commitment TEXT NOT NULL CHECK (commitment IN ('explicit', 'uncertain')),
    owner_label TEXT CHECK (owner_label IS NULL OR owner_label GLOB '[A-Z]'),
    due_text TEXT,
    due_date TEXT,
    due_date_basis TEXT,
    review_state TEXT NOT NULL DEFAULT 'pending' CHECK (review_state IN ('pending', 'accepted', 'dismissed')),
    review_note TEXT,
    reviewed_at_ms INTEGER,
    created_at_ms INTEGER NOT NULL,
    -- Set only by an admin, and only while review_state = 'accepted'. NULL means open.
    -- Clearing it reopens the task; completion never deletes the row or its citation.
    completed_at_ms INTEGER,
    completion_note TEXT,
    -- How a due date that depends on the recording date was anchored: 'chunk_local_date',
    -- 'unknown_recording_time' or 'chunk_spans_local_midnight'. NULL for explicit dates,
    -- no due expression, or rows created before schema 4 (legacy recording-start anchor).
    due_date_reference TEXT,
    -- Latest segment_revisions.version of the source segment (correction or clear) that an
    -- admin observed at the last explicit review; NULL when no revision existed then. When
    -- the segment's latest revision version differs, the task needs a human recheck and is
    -- held from follow-ups. Set only by the review endpoint and never lowered.
    review_evidence_version INTEGER,
    -- Schema 8. recordings.clock_revision in force when due_date/basis/reference were derived.
    -- A recording-date-dependent due date whose value differs from the recording's current
    -- revision is held from follow-ups until an admin revalidates it explicitly.
    due_clock_revision INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS task_candidates_recording ON task_candidates(recording_id);

-- Schema 8: append-only history of admin recording clock corrections. reason is private admin
-- text, returned only by admin endpoints. previous_* is the effective clock replaced.
CREATE TABLE IF NOT EXISTS recording_clock_revisions (
    id INTEGER PRIMARY KEY,
    recording_id TEXT NOT NULL REFERENCES recordings(id),
    revision INTEGER NOT NULL CHECK (revision >= 1),
    start_at_ms INTEGER NOT NULL,
    start_input TEXT NOT NULL,
    end_at_ms INTEGER,
    end_input TEXT,
    reason TEXT NOT NULL,
    previous_start_at_ms INTEGER,
    previous_end_at_ms INTEGER,
    previous_audio_expires_at_ms INTEGER NOT NULL,
    audio_expires_at_ms INTEGER NOT NULL CHECK (audio_expires_at_ms <= previous_audio_expires_at_ms),
    created_at_ms INTEGER NOT NULL,
    created_by_token_id INTEGER REFERENCES api_tokens(id),
    CHECK (end_at_ms IS NULL OR end_at_ms > start_at_ms),
    UNIQUE (recording_id, revision)
);
CREATE TRIGGER IF NOT EXISTS recording_clock_revisions_no_update BEFORE UPDATE ON recording_clock_revisions
BEGIN SELECT RAISE(ABORT, 'recording_clock_revisions is append-only'); END;
-- Schema 8: append-only audit of explicit admin due-date revalidations after a clock correction.
CREATE TABLE IF NOT EXISTS task_due_revalidations (
    id INTEGER PRIMARY KEY,
    task_id INTEGER NOT NULL REFERENCES task_candidates(id),
    clock_revision INTEGER NOT NULL,
    previous_due_clock_revision INTEGER NOT NULL,
    previous_due_date TEXT,
    previous_due_date_basis TEXT,
    previous_due_date_reference TEXT,
    due_date TEXT,
    due_date_basis TEXT,
    due_date_reference TEXT,
    created_at_ms INTEGER NOT NULL,
    created_by_token_id INTEGER REFERENCES api_tokens(id)
);
CREATE TRIGGER IF NOT EXISTS task_due_revalidations_no_update BEFORE UPDATE ON task_due_revalidations
BEGIN SELECT RAISE(ABORT, 'task_due_revalidations is append-only'); END;
-- The ingest clock and receipt are provenance; corrections go to the clock_* columns.
CREATE TRIGGER IF NOT EXISTS recordings_ingest_clock_immutable
BEFORE UPDATE OF occurred_at_ms, recorded_at_trusted, client_recorded_at, recorded_at_basis, received_at_ms,
    client_recorded_end_at, recorded_end_basis, source_end_at_ms, retention_basis ON recordings
WHEN NEW.occurred_at_ms IS NOT OLD.occurred_at_ms OR NEW.recorded_at_trusted IS NOT OLD.recorded_at_trusted
     OR NEW.client_recorded_at IS NOT OLD.client_recorded_at OR NEW.recorded_at_basis IS NOT OLD.recorded_at_basis
     OR NEW.received_at_ms IS NOT OLD.received_at_ms OR NEW.client_recorded_end_at IS NOT OLD.client_recorded_end_at
     OR NEW.recorded_end_basis IS NOT OLD.recorded_end_basis OR NEW.source_end_at_ms IS NOT OLD.source_end_at_ms
     OR NEW.retention_basis IS NOT OLD.retention_basis
BEGIN SELECT RAISE(ABORT, 'the ingest recording clock and receipt are immutable; append a clock revision'); END;
-- Clock revisions only grow and audio expiry is never extended.
CREATE TRIGGER IF NOT EXISTS recordings_clock_monotonic
BEFORE UPDATE OF clock_revision, audio_expires_at_ms ON recordings
WHEN NEW.clock_revision < OLD.clock_revision OR NEW.audio_expires_at_ms > OLD.audio_expires_at_ms
BEGIN SELECT RAISE(ABORT, 'clock_revision may not decrease and audio expiry may not be extended'); END;

-- Append-only history of human transcript corrections. The machine transcript stays in
-- segments.text; the latest event per segment decides the current text: 'correct' uses
-- this row's text, 'clear' falls back to the original. Normal API operations only append.
-- Explicit archive erasure is a separate operation and must be able to delete sensitive text.
CREATE TABLE IF NOT EXISTS segment_revisions (
    id INTEGER PRIMARY KEY,
    segment_id INTEGER NOT NULL REFERENCES segments(id),
    recording_id TEXT NOT NULL REFERENCES recordings(id),
    -- 1, 2, ... per segment, in event order.
    version INTEGER NOT NULL CHECK (version >= 1),
    action TEXT NOT NULL CHECK (action IN ('correct', 'clear')),
    text TEXT,
    text_norm TEXT,
    note TEXT,
    created_at_ms INTEGER NOT NULL,
    -- Admin token that recorded the event (provenance only).
    created_by_token_id INTEGER REFERENCES api_tokens(id),
    CHECK ((action = 'correct' AND text IS NOT NULL AND text_norm IS NOT NULL)
           OR (action = 'clear' AND text IS NULL AND text_norm IS NULL)),
    UNIQUE (segment_id, version)
);

CREATE TRIGGER IF NOT EXISTS segment_revisions_no_update BEFORE UPDATE ON segment_revisions
BEGIN SELECT RAISE(ABORT, 'segment_revisions is append-only'); END;
-- The transcribed text and its citation offsets never change after insert.
CREATE TRIGGER IF NOT EXISTS segments_source_immutable
BEFORE UPDATE OF text, text_norm, start_ms, end_ms, recording_id, chunk_id ON segments
WHEN NEW.text IS NOT OLD.text OR NEW.text_norm IS NOT OLD.text_norm OR NEW.start_ms IS NOT OLD.start_ms
     OR NEW.end_ms IS NOT OLD.end_ms OR NEW.recording_id IS NOT OLD.recording_id OR NEW.chunk_id IS NOT OLD.chunk_id
BEGIN SELECT RAISE(ABORT, 'segment source text and offsets are immutable; append a revision instead'); END;

-- Schema 9: one marker per recording whose transcript an admin erased (FR-07, see
-- agentch.transcript_erasure). Holds counts and provenance only, never erased text. No restore:
-- the marker cannot be updated or deleted, and while it exists no transcript-derived row can be
-- inserted again for the recording.
CREATE TABLE IF NOT EXISTS transcript_erasures (
    recording_id TEXT PRIMARY KEY REFERENCES recordings(id),
    erasure_id TEXT NOT NULL UNIQUE,
    erased_at_ms INTEGER NOT NULL,
    segments_erased INTEGER NOT NULL,
    revisions_erased INTEGER NOT NULL,
    tasks_erased INTEGER NOT NULL,
    due_revalidations_erased INTEGER NOT NULL,
    speakers_erased INTEGER NOT NULL,
    created_by_token_id INTEGER REFERENCES api_tokens(id)
);
CREATE TRIGGER IF NOT EXISTS transcript_erasures_no_update BEFORE UPDATE ON transcript_erasures
BEGIN SELECT RAISE(ABORT, 'transcript_erasures is append-only'); END;
CREATE TRIGGER IF NOT EXISTS transcript_erasures_no_delete BEFORE DELETE ON transcript_erasures
BEGIN SELECT RAISE(ABORT, 'transcript erasure cannot be undone'); END;
CREATE TRIGGER IF NOT EXISTS segments_erased_recording BEFORE INSERT ON segments
WHEN EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = NEW.recording_id)
BEGIN SELECT RAISE(ABORT, 'the transcript of this recording was erased'); END;
CREATE TRIGGER IF NOT EXISTS segment_revisions_erased_recording BEFORE INSERT ON segment_revisions
WHEN EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = NEW.recording_id)
BEGIN SELECT RAISE(ABORT, 'the transcript of this recording was erased'); END;
CREATE TRIGGER IF NOT EXISTS task_candidates_erased_recording BEFORE INSERT ON task_candidates
WHEN EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = NEW.recording_id)
BEGIN SELECT RAISE(ABORT, 'the transcript of this recording was erased'); END;
CREATE TRIGGER IF NOT EXISTS recording_speakers_erased_recording BEFORE INSERT ON recording_speakers
WHEN EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = NEW.recording_id)
BEGIN SELECT RAISE(ABORT, 'the transcript of this recording was erased'); END;
-- An erased recording never goes back to the transcription pipeline.
CREATE TRIGGER IF NOT EXISTS recordings_erased_status_fixed BEFORE UPDATE OF status ON recordings
WHEN NEW.status IS NOT OLD.status AND EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = OLD.id)
BEGIN SELECT RAISE(ABORT, 'the transcript of this recording was erased'); END;

-- Schema 9: per-recording counter bumped (by the triggers below) on every insert, update or delete
-- of a deletable transcript row. It is part of the erasure preview_token so a note-only change
-- within the same millisecond still makes a preview stale. Never decreases, never deleted, holds
-- no text. A recording without any such row has no counter row (read as 0).
CREATE TABLE IF NOT EXISTS transcript_mutations (
    recording_id TEXT NOT NULL PRIMARY KEY REFERENCES recordings(id),
    counter INTEGER NOT NULL CHECK (counter >= 1)
);
CREATE TRIGGER IF NOT EXISTS transcript_mutations_monotonic BEFORE UPDATE ON transcript_mutations
WHEN NEW.counter <= OLD.counter OR NEW.recording_id IS NOT OLD.recording_id
BEGIN SELECT RAISE(ABORT, 'transcript_mutations counters only increase'); END;
CREATE TRIGGER IF NOT EXISTS transcript_mutations_no_delete BEFORE DELETE ON transcript_mutations
BEGIN SELECT RAISE(ABORT, 'transcript_mutations counters are never deleted'); END;
"""


def _transcript_mutation_triggers() -> str:
    bump = ("INSERT INTO transcript_mutations (recording_id, counter) VALUES ({ref}.recording_id, 1) "
            "ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1;")
    out = []
    for table in ("segments", "segment_revisions", "task_candidates", "recording_speakers"):
        for event, refs in (("INSERT", ("NEW",)), ("UPDATE", ("OLD", "NEW")), ("DELETE", ("OLD",))):
            body = " ".join(bump.format(ref=ref) for ref in refs)  # UPDATE bumps twice: harmless, still monotonic
            out.append(f"CREATE TRIGGER IF NOT EXISTS {table}_mutation_{event.lower()} AFTER {event} ON {table}\n"
                       f"BEGIN {body} END;")
    # task_due_revalidations has no recording_id; it is reached through its task (which erasure
    # deletes after its revalidations, so the lookup still resolves on delete).
    for event, ref in (("INSERT", "NEW"), ("DELETE", "OLD")):
        out.append(
            f"CREATE TRIGGER IF NOT EXISTS task_due_revalidations_mutation_{event.lower()} "
            f"AFTER {event} ON task_due_revalidations\nBEGIN INSERT INTO transcript_mutations (recording_id, counter) "
            f"SELECT recording_id, 1 FROM task_candidates WHERE id = {ref}.task_id "
            "ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;"
        )
    return "\n".join(out) + "\n"


SCHEMA += _transcript_mutation_triggers()


def connect(db_path: Path) -> sqlite3.Connection:
    # check_same_thread=False: FastAPI may open and close a request's connection on
    # different threadpool threads. A connection is still never used concurrently.
    conn = sqlite3.connect(db_path, timeout=30.0, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def init_db(db_path: Path) -> None:
    """Creates the schema if needed and refuses to run against an unknown schema version."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(db_path.parent, 0o700)
    conn = connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        _migrate_existing(conn)
        conn.executescript(SCHEMA)
        with transaction(conn):
            row = conn.execute("SELECT version FROM schema_meta").fetchone()
            if row is None:
                conn.execute("INSERT INTO schema_meta (version) VALUES (?)", (SCHEMA_VERSION,))
            elif row["version"] != SCHEMA_VERSION:
                raise RuntimeError(
                    f"database schema version {row['version']} is not supported by this build "
                    f"(expected {SCHEMA_VERSION}); no migration exists yet"
                )
            conn.execute(_BACKFILL_SPEAKER_IDS)
    finally:
        conn.close()
    os.chmod(db_path, 0o600)


def _migrate_existing(conn: sqlite3.Connection) -> None:
    """Upgrades a version-1 to -8 database to 9 in place, one version step at a time, in one transaction.

    Runs before SCHEMA so its CREATE IF NOT EXISTS is a no-op for existing tables.
    A table that does not exist yet is skipped; SCHEMA then creates it with the
    current columns.
    """
    if not _table_exists(conn, "schema_meta"):
        return
    with transaction(conn):
        row = conn.execute("SELECT version FROM schema_meta").fetchone()
        if row is None:
            return
        version = row["version"]
        if version == 1:
            for statement in _MIGRATION_1_TO_2:
                conn.execute(statement)
            version = 2
        if version == 2:
            if _table_exists(conn, "task_candidates"):
                for statement in _MIGRATION_2_TO_3:
                    conn.execute(statement)
            version = 3
        if version == 3:
            if _table_exists(conn, "task_candidates"):
                for statement in _MIGRATION_3_TO_4:
                    conn.execute(statement)
            version = 4
        if version == 4:
            if _table_exists(conn, "recording_speakers"):
                for statement in _MIGRATION_4_TO_5:
                    conn.execute(statement)
                conn.execute(_BACKFILL_SPEAKER_IDS)
            version = 5
        if version == 5:
            if _table_exists(conn, "task_candidates"):
                for statement in _MIGRATION_5_TO_6:
                    conn.execute(statement)
            version = 6  # segment_revisions and its triggers are created by SCHEMA
        if version == 6:
            if _table_exists(conn, "recordings"):
                present = {r["name"] for r in conn.execute("PRAGMA table_info(recordings)")}
                for statement in _MIGRATION_6_TO_7:
                    if statement.split()[5] not in present:  # "ALTER TABLE recordings ADD COLUMN <name> ..."
                        conn.execute(statement)
            version = 7
        if version == 7:
            for table, statements in (
                ("recordings", _MIGRATION_7_TO_8_RECORDINGS), ("task_candidates", _MIGRATION_7_TO_8_TASKS)
            ):
                if _table_exists(conn, table):
                    present = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
                    for statement in statements:
                        if statement.split()[5] not in present:  # "ALTER TABLE <t> ADD COLUMN <name> ..."
                            conn.execute(statement)
            version = 8  # recording_clock_revisions and the clock triggers are created by SCHEMA
        if version == 8:
            # 8 -> 9 adds transcript_erasures and its guard triggers (created by SCHEMA). No
            # existing row is changed and no recording is marked erased. transcript_mutations starts
            # empty (counter 0) and only counts changes made after the upgrade.
            version = 9
        if version != row["version"]:
            conn.execute("UPDATE schema_meta SET version = ?", (version,))


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() is not None


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")
