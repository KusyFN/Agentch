"""SQLite schema and connection helpers.

Connections run in autocommit mode; every multi-statement change uses
transaction(), which takes the write lock up front (BEGIN IMMEDIATE) so the API
and worker processes never interleave partial updates.
"""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 20

# Version 9 -> 10 (per-segment transcript erasure, FR-07): these tables are rebuilt with
# INTEGER PRIMARY KEY AUTOINCREMENT, so an id of a deleted row (by recording- or segment-wide
# erasure) is never handed out again: a stale citation, task id or revision reference can never
# resolve to a later row. Every row keeps its id and every column value; sqlite_sequence starts at
# the current maximum id. Ids reused before the upgrade (schema 9 recording-wide erasure of the
# highest ids followed by new rows) cannot be detected or undone.
AUTOINCREMENT_TABLES = ("segments", "segment_revisions", "task_candidates", "task_due_revalidations")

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
    id INTEGER PRIMARY KEY AUTOINCREMENT,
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
    id INTEGER PRIMARY KEY AUTOINCREMENT,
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
    id INTEGER PRIMARY KEY AUTOINCREMENT,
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
    id INTEGER PRIMARY KEY AUTOINCREMENT,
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

-- Schema 10: one tombstone per erased segment (FR-07 per-segment erasure, see
-- agentch.segment_erasure). Identity and immutable provenance only (recording, segment id, chunk
-- index and original offsets), never text, notes or names. No restore: it cannot be updated or
-- deleted. recording_id has no foreign key so a tombstone from an erasure manifest can also reserve
-- a segment id of a recording missing from a restored backup. segments ids are AUTOINCREMENT and
-- never reused; the triggers below are a backstop, never an allocation blocker.
CREATE TABLE IF NOT EXISTS segment_erasures (
    segment_id INTEGER PRIMARY KEY,
    recording_id TEXT NOT NULL,
    erasure_id TEXT NOT NULL UNIQUE,
    -- 'admin_api': erased by the admin API (or an offline manifest apply that found the exact row);
    -- 'manifest_reservation': the segment was absent from this database when a manifest was applied
    -- (pre-transcription backup); only the id and recording are reserved, nothing was erased here.
    origin TEXT NOT NULL CHECK (origin IN ('admin_api', 'manifest_reservation')),
    chunk_index INTEGER,
    start_ms INTEGER,
    end_ms INTEGER,
    erased_at_ms INTEGER NOT NULL,
    revisions_erased INTEGER NOT NULL DEFAULT 0,
    tasks_erased INTEGER NOT NULL DEFAULT 0,
    due_revalidations_erased INTEGER NOT NULL DEFAULT 0,
    speakers_erased INTEGER NOT NULL DEFAULT 0,
    created_by_token_id INTEGER
);
CREATE INDEX IF NOT EXISTS segment_erasures_recording ON segment_erasures(recording_id);
CREATE TRIGGER IF NOT EXISTS segment_erasures_no_update BEFORE UPDATE ON segment_erasures
BEGIN SELECT RAISE(ABORT, 'segment_erasures is append-only'); END;
CREATE TRIGGER IF NOT EXISTS segment_erasures_no_delete BEFORE DELETE ON segment_erasures
BEGIN SELECT RAISE(ABORT, 'segment erasure cannot be undone'); END;
-- A recording with an erased segment is never transcribed again (no reprocessing path may bring the
-- segment back), and an erased segment id is never inserted or cited again.
CREATE TRIGGER IF NOT EXISTS segments_erased_segment BEFORE INSERT ON segments
WHEN EXISTS (SELECT 1 FROM segment_erasures WHERE segment_id = NEW.id OR recording_id = NEW.recording_id)
BEGIN SELECT RAISE(ABORT, 'a segment of this recording was erased; it cannot be transcribed again'); END;
CREATE TRIGGER IF NOT EXISTS segment_revisions_erased_segment BEFORE INSERT ON segment_revisions
WHEN EXISTS (SELECT 1 FROM segment_erasures WHERE segment_id = NEW.segment_id)
BEGIN SELECT RAISE(ABORT, 'this segment was erased'); END;
CREATE TRIGGER IF NOT EXISTS task_candidates_erased_segment BEFORE INSERT ON task_candidates
WHEN EXISTS (SELECT 1 FROM segment_erasures WHERE segment_id = NEW.segment_id)
BEGIN SELECT RAISE(ABORT, 'this segment was erased'); END;
CREATE TRIGGER IF NOT EXISTS segments_erased_segment_relink BEFORE UPDATE OF id ON segments
WHEN EXISTS (SELECT 1 FROM segment_erasures WHERE segment_id = NEW.id)
BEGIN SELECT RAISE(ABORT, 'this segment was erased'); END;
CREATE TRIGGER IF NOT EXISTS task_candidates_erased_segment_relink BEFORE UPDATE OF segment_id ON task_candidates
WHEN EXISTS (SELECT 1 FROM segment_erasures WHERE segment_id = NEW.segment_id)
BEGIN SELECT RAISE(ABORT, 'this segment was erased'); END;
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

# Schema 11: durable boundary between streaming pass 1 and pass 2 (Issue #18, see
# agentch.analysis_checkpoint). At most one small row per recording, written only by the lease owner
# after a verified pass 1, deleted in the same transaction that registers the chunks, by any job
# failure, and whenever the recording's audio expires, is purged or its original is deleted. It
# holds no PCM, levels or text. Triggers make the cleanup atomic with those events and refuse rows
# for purged or erased recordings or ones that already have chunks.
CHECKPOINT_SCHEMA = """
CREATE TABLE IF NOT EXISTS streaming_analysis_checkpoints (
    recording_id TEXT PRIMARY KEY REFERENCES recordings(id),
    format_version INTEGER NOT NULL,
    -- Claim that wrote the row; a reader must hold a strictly newer claim.
    lease_generation INTEGER NOT NULL,
    original_audio_file_id INTEGER NOT NULL,
    original_relative_path TEXT NOT NULL,
    original_byte_size INTEGER NOT NULL,
    original_sha256 TEXT NOT NULL,
    decoder_fingerprint TEXT NOT NULL,
    analysis_fingerprint TEXT NOT NULL,
    sample_rate INTEGER NOT NULL,
    total_samples INTEGER NOT NULL,
    pcm_crc32 INTEGER NOT NULL,
    threshold_dbfs REAL NOT NULL,
    noise_floor_dbfs REAL NOT NULL,
    -- [[start_ms, end_ms], ...] on the original timeline; bounded by max_chunks_per_recording.
    regions_json TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL
);
CREATE TRIGGER IF NOT EXISTS streaming_analysis_checkpoints_guard BEFORE INSERT ON streaming_analysis_checkpoints
WHEN EXISTS (SELECT 1 FROM recordings WHERE id = NEW.recording_id AND audio_purged_at_ms IS NOT NULL)
     OR EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = NEW.recording_id)
     OR EXISTS (SELECT 1 FROM segment_erasures WHERE recording_id = NEW.recording_id)
     OR EXISTS (SELECT 1 FROM chunks WHERE recording_id = NEW.recording_id)
BEGIN SELECT RAISE(ABORT, 'no analysis checkpoint for a purged, erased or already chunked recording'); END;
CREATE TRIGGER IF NOT EXISTS streaming_analysis_checkpoints_on_purge
AFTER UPDATE OF audio_purged_at_ms, audio_expires_at_ms ON recordings
WHEN NEW.audio_purged_at_ms IS NOT NULL OR NEW.audio_expires_at_ms < OLD.audio_expires_at_ms
BEGIN DELETE FROM streaming_analysis_checkpoints WHERE recording_id = NEW.id; END;
CREATE TRIGGER IF NOT EXISTS streaming_analysis_checkpoints_on_original_delete
AFTER UPDATE OF deleted_at_ms ON audio_files
WHEN NEW.kind = 'original' AND NEW.deleted_at_ms IS NOT NULL
BEGIN DELETE FROM streaming_analysis_checkpoints WHERE recording_id = NEW.recording_id; END;
CREATE TRIGGER IF NOT EXISTS streaming_analysis_checkpoints_on_chunks AFTER INSERT ON chunks
BEGIN DELETE FROM streaming_analysis_checkpoints WHERE recording_id = NEW.recording_id; END;
CREATE TRIGGER IF NOT EXISTS streaming_analysis_checkpoints_on_transcript_erasure AFTER INSERT ON transcript_erasures
BEGIN DELETE FROM streaming_analysis_checkpoints WHERE recording_id = NEW.recording_id; END;
CREATE TRIGGER IF NOT EXISTS streaming_analysis_checkpoints_on_segment_erasure AFTER INSERT ON segment_erasures
BEGIN DELETE FROM streaming_analysis_checkpoints WHERE recording_id = NEW.recording_id; END;
"""

SCHEMA += CHECKPOINT_SCHEMA

# Schema 12: explicit admin cancellation and restore of existing task candidates (FR-06.4 slice, see
# agentch.task_cancellation). Cancellation is neither review dismissal nor completion: it is an
# append-only event log per task, and the latest event decides the state ('cancel' = canceled; no
# event or 'restore' = active). Existing tasks have no event and stay active; no task_candidates
# column is added or changed. reason is private admin text, returned only by admin endpoints.
# Events are deleted only with their task (explicit erasure or ON DELETE CASCADE as a backstop),
# and every insert/delete bumps the recording's transcript_mutations counter so an erasure preview
# made before a cancel or restore is stale. The guard trigger enforces the transition rules in the
# database: revisions are 1, 2, ... per task without gaps or duplicates, actions alternate (cancel
# first), the recording id matches the task, and a completed or dismissed task is never canceled.
# While a task is canceled its review state and completion cannot change (restore it first).
CANCELLATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS task_cancellation_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id INTEGER NOT NULL REFERENCES task_candidates(id) ON DELETE CASCADE,
    -- Copy of the task's recording (checked on insert), so the mutation counter can be bumped on delete.
    recording_id TEXT NOT NULL,
    -- 1, 2, ... per task, in event order (optimistic expected_revision of the admin API).
    revision INTEGER NOT NULL CHECK (revision >= 1),
    action TEXT NOT NULL CHECK (action IN ('cancel', 'restore')),
    -- Private admin text; never returned by read-scope views or MCP.
    reason TEXT,
    created_at_ms INTEGER NOT NULL,
    created_by_token_id INTEGER REFERENCES api_tokens(id),
    UNIQUE (task_id, revision)
);
CREATE TRIGGER IF NOT EXISTS task_cancellation_events_no_update BEFORE UPDATE ON task_cancellation_events
BEGIN SELECT RAISE(ABORT, 'task_cancellation_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS task_cancellation_events_guard BEFORE INSERT ON task_cancellation_events
WHEN NOT EXISTS (SELECT 1 FROM task_candidates AS t WHERE t.id = NEW.task_id AND t.recording_id = NEW.recording_id)
     OR NEW.revision IS NOT (SELECT COALESCE(MAX(x.revision), 0) + 1 FROM task_cancellation_events AS x
                             WHERE x.task_id = NEW.task_id)
     OR NEW.action IS COALESCE((SELECT x.action FROM task_cancellation_events AS x WHERE x.task_id = NEW.task_id
                                ORDER BY x.revision DESC LIMIT 1), 'restore')
     OR (NEW.action = 'cancel' AND EXISTS (SELECT 1 FROM task_candidates AS t WHERE t.id = NEW.task_id
                                           AND (t.completed_at_ms IS NOT NULL OR t.review_state = 'dismissed')))
BEGIN SELECT RAISE(ABORT, 'invalid task cancellation transition'); END;
CREATE TRIGGER IF NOT EXISTS task_cancellation_events_mutation_insert AFTER INSERT ON task_cancellation_events
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (NEW.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
CREATE TRIGGER IF NOT EXISTS task_cancellation_events_mutation_delete AFTER DELETE ON task_cancellation_events
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (OLD.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
CREATE TRIGGER IF NOT EXISTS task_cancellation_freezes_task
BEFORE UPDATE OF review_state, completed_at_ms ON task_candidates
WHEN (NEW.review_state IS NOT OLD.review_state OR NEW.completed_at_ms IS NOT OLD.completed_at_ms)
     AND (SELECT x.action FROM task_cancellation_events AS x WHERE x.task_id = OLD.id
          ORDER BY x.revision DESC LIMIT 1) = 'cancel'
BEGIN SELECT RAISE(ABORT, 'a canceled task must be restored before its review or completion changes'); END;
"""

SCHEMA += CANCELLATION_SCHEMA

# Schema 13: local follow-up dedupe ledger (FR-06.6 first slice, see agentch.follow_up_ledger). An admin
# explicitly stages a currently eligible, accepted follow-up; nothing is sent, scheduled or delivered.
# Holds ids, keys and bounded basis metadata only: never task/transcript text, notes, names, recipients,
# tokens or audio. At most one unsuppressed entry per task (partial unique index). Suppression is a
# one-way, terminal transition set by the triggers below whenever evidence that matters changes (review,
# completion, due fields/clock revalidation, owner reassignment, cancellation or restore, a transcript
# revision of the source segment, or a correction of a clock the due date depends on), so a later reopen, restore or
# re-accept never reactivates an old entry; a new explicit stage creates a new entry. Rows are deleted
# only with their task (explicit erasure, ON DELETE CASCADE as a backstop); every insert, update and
# delete bumps the recording's transcript_mutations counter so an earlier erasure preview goes stale.
LEDGER_SUPPRESSION_REASONS = (
    "review_changed", "completed", "due_changed", "canceled", "transcript_revised", "recording_clock_corrected",
    "evidence_changed", "expired",
)
LEDGER_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS follow_up_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    -- Stable opaque id ('ful_' + 32 hex) returned to the admin; never derived from content.
    entry_id TEXT NOT NULL UNIQUE CHECK (length(entry_id) = 36 AND entry_id GLOB 'ful_*'),
    task_id INTEGER NOT NULL REFERENCES task_candidates(id) ON DELETE CASCADE,
    -- Copies of the task's recording and source segment (checked on insert).
    recording_id TEXT NOT NULL,
    segment_id INTEGER NOT NULL,
    -- 'fev_' + SHA-256 over the basis below; equal evidence = same entry.
    evidence_key TEXT NOT NULL CHECK (length(evidence_key) = 68),
    change_key TEXT NOT NULL CHECK (length(change_key) <= 64),
    due_date TEXT NOT NULL CHECK (length(due_date) = 10),
    staged_local_date TEXT NOT NULL CHECK (length(staged_local_date) = 10),
    overdue_days INTEGER NOT NULL CHECK (overdue_days BETWEEN 0 AND 30),
    due_within_days INTEGER NOT NULL CHECK (due_within_days BETWEEN 0 AND 30),
    source_revision_version INTEGER NOT NULL,
    cancellation_revision INTEGER NOT NULL,
    due_clock_revision INTEGER NOT NULL,
    staged_at_ms INTEGER NOT NULL,
    staged_by_token_id INTEGER REFERENCES api_tokens(id),
    -- NULL = not suppressed. Set once, never cleared.
    suppression_reason TEXT CHECK (suppression_reason IS NULL OR suppression_reason IN
        ({", ".join(f"'{r}'" for r in LEDGER_SUPPRESSION_REASONS)}))
);
CREATE UNIQUE INDEX IF NOT EXISTS follow_up_ledger_one_active ON follow_up_ledger(task_id)
    WHERE suppression_reason IS NULL;
-- Per-task monotonic generation of the material follow-up evidence (hashed into the evidence key).
-- Review state, completion and due fields can return to an earlier value (complete -> reopen,
-- accepted -> dismissed -> accepted, a same-date due revalidation, an owner reassigned and back), so the
-- values alone are not an optimistic snapshot. The trigger below bumps this counter on every actual
-- change of one of those fields, so any such ABA sequence yields a different key, even within one
-- millisecond. No row = generation 0 (never changed since schema 13). Ledger inserts and suppressions
-- never touch it, so an identical replay right after staging still matches. Holds ids and counters only.
CREATE TABLE IF NOT EXISTS follow_up_task_generations (
    task_id INTEGER PRIMARY KEY REFERENCES task_candidates(id) ON DELETE CASCADE,
    generation INTEGER NOT NULL CHECK (generation >= 1)
);
CREATE TRIGGER IF NOT EXISTS follow_up_ledger_generation
AFTER UPDATE OF review_state, completed_at_ms, review_evidence_version, commitment, owner_label, due_date,
    due_date_basis, due_date_reference, due_clock_revision, segment_id, recording_id ON task_candidates
WHEN NEW.review_state IS NOT OLD.review_state OR NEW.completed_at_ms IS NOT OLD.completed_at_ms
     OR NEW.review_evidence_version IS NOT OLD.review_evidence_version OR NEW.commitment IS NOT OLD.commitment
     OR NEW.owner_label IS NOT OLD.owner_label
     OR NEW.due_date IS NOT OLD.due_date OR NEW.due_date_basis IS NOT OLD.due_date_basis
     OR NEW.due_date_reference IS NOT OLD.due_date_reference OR NEW.due_clock_revision IS NOT OLD.due_clock_revision
     OR NEW.segment_id IS NOT OLD.segment_id OR NEW.recording_id IS NOT OLD.recording_id
BEGIN INSERT INTO follow_up_task_generations (task_id, generation) VALUES (NEW.id, 1)
      ON CONFLICT (task_id) DO UPDATE SET generation = generation + 1; END;
CREATE INDEX IF NOT EXISTS follow_up_ledger_recording ON follow_up_ledger(recording_id);
CREATE TRIGGER IF NOT EXISTS follow_up_ledger_guard BEFORE INSERT ON follow_up_ledger
WHEN NEW.suppression_reason IS NOT NULL
     OR NOT EXISTS (SELECT 1 FROM task_candidates AS t WHERE t.id = NEW.task_id AND t.recording_id = NEW.recording_id
                    AND t.segment_id = NEW.segment_id AND t.review_state = 'accepted' AND t.commitment = 'explicit'
                    AND t.completed_at_ms IS NULL AND t.due_date IS NEW.due_date)
     OR (SELECT x.action FROM task_cancellation_events AS x WHERE x.task_id = NEW.task_id
         ORDER BY x.revision DESC LIMIT 1) IS 'cancel'
BEGIN SELECT RAISE(ABORT, 'only an accepted, open, active task can be staged'); END;
CREATE TRIGGER IF NOT EXISTS follow_up_ledger_suppress_only BEFORE UPDATE ON follow_up_ledger
WHEN OLD.suppression_reason IS NOT NULL OR NEW.suppression_reason IS NULL
     OR NEW.id IS NOT OLD.id OR NEW.entry_id IS NOT OLD.entry_id OR NEW.task_id IS NOT OLD.task_id
     OR NEW.recording_id IS NOT OLD.recording_id OR NEW.segment_id IS NOT OLD.segment_id
     OR NEW.evidence_key IS NOT OLD.evidence_key OR NEW.change_key IS NOT OLD.change_key
     OR NEW.due_date IS NOT OLD.due_date OR NEW.staged_local_date IS NOT OLD.staged_local_date
     OR NEW.overdue_days IS NOT OLD.overdue_days OR NEW.due_within_days IS NOT OLD.due_within_days
     OR NEW.source_revision_version IS NOT OLD.source_revision_version
     OR NEW.cancellation_revision IS NOT OLD.cancellation_revision
     OR NEW.due_clock_revision IS NOT OLD.due_clock_revision OR NEW.staged_at_ms IS NOT OLD.staged_at_ms
     OR NEW.staged_by_token_id IS NOT OLD.staged_by_token_id
BEGIN SELECT RAISE(ABORT, 'a follow-up ledger entry only changes by one terminal suppression'); END;
CREATE TRIGGER IF NOT EXISTS follow_up_ledger_mutation_insert AFTER INSERT ON follow_up_ledger
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (NEW.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
CREATE TRIGGER IF NOT EXISTS follow_up_ledger_mutation_update AFTER UPDATE ON follow_up_ledger
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (NEW.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
CREATE TRIGGER IF NOT EXISTS follow_up_ledger_mutation_delete AFTER DELETE ON follow_up_ledger
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (OLD.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
CREATE TRIGGER IF NOT EXISTS follow_up_ledger_on_task_change AFTER UPDATE ON task_candidates
WHEN NEW.review_state IS NOT OLD.review_state OR NEW.completed_at_ms IS NOT OLD.completed_at_ms
     OR NEW.review_evidence_version IS NOT OLD.review_evidence_version OR NEW.commitment IS NOT OLD.commitment
     OR NEW.owner_label IS NOT OLD.owner_label
     OR NEW.due_date IS NOT OLD.due_date OR NEW.due_date_basis IS NOT OLD.due_date_basis
     OR NEW.due_date_reference IS NOT OLD.due_date_reference OR NEW.due_clock_revision IS NOT OLD.due_clock_revision
     OR NEW.segment_id IS NOT OLD.segment_id OR NEW.recording_id IS NOT OLD.recording_id
BEGIN UPDATE follow_up_ledger SET suppression_reason = CASE
        WHEN NEW.completed_at_ms IS NOT NULL AND OLD.completed_at_ms IS NULL THEN 'completed'
        WHEN NEW.review_state IS NOT OLD.review_state OR NEW.review_evidence_version IS NOT OLD.review_evidence_version
            THEN 'review_changed'
        WHEN NEW.due_date IS NOT OLD.due_date OR NEW.due_date_basis IS NOT OLD.due_date_basis
             OR NEW.due_date_reference IS NOT OLD.due_date_reference
             OR NEW.due_clock_revision IS NOT OLD.due_clock_revision THEN 'due_changed'
        ELSE 'evidence_changed' END
      WHERE task_id = OLD.id AND suppression_reason IS NULL; END;
CREATE TRIGGER IF NOT EXISTS follow_up_ledger_on_cancellation AFTER INSERT ON task_cancellation_events
BEGIN UPDATE follow_up_ledger SET suppression_reason = 'canceled'
      WHERE task_id = NEW.task_id AND suppression_reason IS NULL; END;
CREATE TRIGGER IF NOT EXISTS follow_up_ledger_on_revision AFTER INSERT ON segment_revisions
BEGIN UPDATE follow_up_ledger SET suppression_reason = 'transcript_revised'
      WHERE segment_id = NEW.segment_id AND suppression_reason IS NULL; END;
CREATE TRIGGER IF NOT EXISTS follow_up_ledger_on_clock AFTER UPDATE OF clock_revision ON recordings
WHEN NEW.clock_revision IS NOT OLD.clock_revision
BEGIN UPDATE follow_up_ledger SET suppression_reason = 'recording_clock_corrected'
      WHERE recording_id = NEW.id AND suppression_reason IS NULL AND task_id IN
          (SELECT t.id FROM task_candidates AS t WHERE t.recording_id = NEW.id AND (t.due_date_reference IS NOT NULL
           OR COALESCE(t.due_date_basis IN ('relative_to_recording_time', 'month_day_year_inferred'), 0))); END;
"""

SCHEMA += LEDGER_SCHEMA

# Schema 14: admin-registered transcript comparison artifacts (FR-03.4 comparison slice, see
# agentch.transcript_comparison). An admin explicitly stores alternate text for ONE existing segment, to
# read it side by side with that segment's machine text and current text. It is not a provider result, not
# a correction and not evidence: nothing here is searched, indexed (no text_norm), cited by tasks, returned
# by read-scope views or MCP, or adopted. Each row records the source segment's latest revision version at
# registration (source_revision_version); when that differs from the segment's current latest version the
# comparison is stale. At most one comparison per (segment, source revision version): a later one needs a
# changed source. Rows are immutable and are deleted only with their segment (segment or recording
# erasure, explicitly; ON DELETE CASCADE as a backstop). Every insert and delete bumps the recording's
# transcript_mutations counter, so an earlier erasure preview goes stale. The guard refuses rows for an
# erased recording or segment, a segment of another recording, or a stale source version.
COMPARISON_SCHEMA = """
CREATE TABLE IF NOT EXISTS transcript_comparisons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    -- Stable opaque id ('tcm_' + 32 hex), never derived from content.
    comparison_id TEXT NOT NULL UNIQUE CHECK (length(comparison_id) = 36 AND comparison_id GLOB 'tcm_*'),
    recording_id TEXT NOT NULL,
    segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    -- Latest segment_revisions.version of the segment at registration (0 = never revised).
    source_revision_version INTEGER NOT NULL CHECK (source_revision_version >= 0),
    -- Admin-chosen name of where the alternate text came from; private admin text.
    label TEXT NOT NULL CHECK (length(label) BETWEEN 1 AND 64),
    -- Alternate text as entered; private admin text, never normalized for search.
    text TEXT NOT NULL CHECK (length(text) BETWEEN 1 AND 4000),
    note TEXT CHECK (note IS NULL OR length(note) BETWEEN 1 AND 500),
    created_at_ms INTEGER NOT NULL,
    created_by_token_id INTEGER REFERENCES api_tokens(id),
    UNIQUE (segment_id, source_revision_version)
);
CREATE INDEX IF NOT EXISTS transcript_comparisons_recording ON transcript_comparisons(recording_id);
CREATE TRIGGER IF NOT EXISTS transcript_comparisons_no_update BEFORE UPDATE ON transcript_comparisons
BEGIN SELECT RAISE(ABORT, 'transcript_comparisons rows are immutable'); END;
CREATE TRIGGER IF NOT EXISTS transcript_comparisons_guard BEFORE INSERT ON transcript_comparisons
WHEN NOT EXISTS (SELECT 1 FROM segments AS s WHERE s.id = NEW.segment_id AND s.recording_id = NEW.recording_id)
     OR EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = NEW.recording_id)
     OR EXISTS (SELECT 1 FROM segment_erasures WHERE segment_id = NEW.segment_id)
     OR EXISTS (SELECT 1 FROM segment_erasures WHERE recording_id = NEW.recording_id)
     OR NEW.source_revision_version IS NOT (SELECT COALESCE(MAX(x.version), 0) FROM segment_revisions AS x
                                            WHERE x.segment_id = NEW.segment_id)
BEGIN SELECT RAISE(ABORT, 'a comparison needs a current, unerased segment of this recording'); END;
CREATE TRIGGER IF NOT EXISTS transcript_comparisons_mutation_insert AFTER INSERT ON transcript_comparisons
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (NEW.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
CREATE TRIGGER IF NOT EXISTS transcript_comparisons_mutation_delete AFTER DELETE ON transcript_comparisons
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (OLD.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
"""

SCHEMA += COMPARISON_SCHEMA

# Schema 15: opt-in native Auday asynchronous tasks (see agentch.auday_async and docs/auday-async.md). One
# row per recording at most (UNIQUE recording_id): the opaque random task id a client polls with, the ingest
# token that owns it, the intake-measured PCM WAV length and the capability expiry. It holds no text, no
# bearer token and no result token: result tokens are HMAC-derived from task_id with a server-side key that is
# never stored here. Rows are immutable; nothing in the transcript pipeline reads them.
AUDAY_ASYNC_SCHEMA = """
CREATE TABLE IF NOT EXISTS auday_async_tasks (
    task_id TEXT PRIMARY KEY CHECK (length(task_id) = 64 AND task_id NOT GLOB '*[^0-9a-f]*'),
    recording_id TEXT NOT NULL UNIQUE REFERENCES recordings(id),
    ingest_token_id INTEGER NOT NULL REFERENCES api_tokens(id),
    response_format TEXT NOT NULL CHECK (response_format IN ('verbose_json')),
    wav_frames INTEGER NOT NULL CHECK (wav_frames > 0),
    wav_sample_rate INTEGER NOT NULL CHECK (wav_sample_rate > 0),
    created_at_ms INTEGER NOT NULL,
    expires_at_ms INTEGER NOT NULL CHECK (expires_at_ms > created_at_ms)
);
CREATE TRIGGER IF NOT EXISTS auday_async_tasks_no_update BEFORE UPDATE ON auday_async_tasks
BEGIN SELECT RAISE(ABORT, 'auday_async_tasks rows are immutable'); END;
"""

SCHEMA += AUDAY_ASYNC_SCHEMA

# Schema 16: chunk-local anonymous speakers from the opt-in diarized OpenAI mode (docs/cloud-speaker-hints.md).
# One row per segment at most, written by the worker in the same transaction as the segment, only when the
# provider returned a speaker for it. The default mode writes no rows. The scope is ONE chunk: ordinal 1 of
# chunk 0 and ordinal 1 of chunk 1 are unrelated, even within one recording, and nothing here is a
# recording-level label (segments.speaker_label), a recording_speakers slot, a task owner, a name or a
# cross-recording identity. An admin confirms a speaker only through the existing segment speaker assignment.
# Rows hold ids and a small ordinal, never text or provider labels; they are immutable and are deleted only
# with their segment (explicit erasure; ON DELETE CASCADE as a backstop).
CHUNK_SPEAKER_SOURCE_OPENAI = "openai_diarized_json"
CHUNK_SPEAKER_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS segment_chunk_speakers (
    segment_id INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
    -- Copies of the segment's recording and chunk (checked on insert).
    recording_id TEXT NOT NULL,
    chunk_id INTEGER NOT NULL REFERENCES chunks(id),
    -- 1, 2, ... in order of first appearance within this chunk's provider response.
    ordinal INTEGER NOT NULL CHECK (ordinal BETWEEN 1 AND 26),
    source TEXT NOT NULL CHECK (source IN ('{CHUNK_SPEAKER_SOURCE_OPENAI}'))
);
CREATE INDEX IF NOT EXISTS segment_chunk_speakers_recording ON segment_chunk_speakers(recording_id);
CREATE TRIGGER IF NOT EXISTS segment_chunk_speakers_no_update BEFORE UPDATE ON segment_chunk_speakers
BEGIN SELECT RAISE(ABORT, 'segment_chunk_speakers rows are immutable'); END;
CREATE TRIGGER IF NOT EXISTS segment_chunk_speakers_guard BEFORE INSERT ON segment_chunk_speakers
WHEN NOT EXISTS (SELECT 1 FROM segments AS s WHERE s.id = NEW.segment_id AND s.recording_id = NEW.recording_id
                 AND s.chunk_id = NEW.chunk_id)
BEGIN SELECT RAISE(ABORT, 'a chunk speaker needs an existing segment of this recording and chunk'); END;
CREATE TRIGGER IF NOT EXISTS segment_chunk_speakers_mutation_insert AFTER INSERT ON segment_chunk_speakers
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (NEW.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
CREATE TRIGGER IF NOT EXISTS segment_chunk_speakers_mutation_delete AFTER DELETE ON segment_chunk_speakers
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (OLD.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
"""

SCHEMA += CHUNK_SPEAKER_SCHEMA

# Schema 17: an admin-curated registry of confirmed people and explicit links from recording-local speaker
# slots to them (Issue #66, see agentch.people and docs/confirmed-people.md). Only an admin creates a person
# and only an admin links one slot of one recording to one person; nothing links automatically: not equal
# chunk-local ordinals, not equal slot display names, not audio (no embeddings or voiceprints are stored).
# people.attributes_json is private admin text, never returned by read-scope views or MCP. The normalized
# display name is unique so the same person is not registered twice by accident; two different people with
# the same name need distinguishable names. A link binds the slot's exact speaker_id (checked on insert), is
# never updated (a correction is delete + insert in one transaction), is deleted with its slot (explicit
# erasure, ON DELETE CASCADE as a backstop) and with its person (explicit deletion). Every link insert and
# delete bumps the recording's transcript_mutations counter, so an earlier erasure preview goes stale.
PEOPLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    -- Stable opaque id ('per_' + 32 hex), random, never derived from the name or audio.
    person_id TEXT NOT NULL UNIQUE CHECK (length(person_id) = 36 AND person_id GLOB 'per_*'),
    display_name TEXT NOT NULL CHECK (length(display_name) BETWEEN 1 AND 64),
    display_name_norm TEXT NOT NULL CHECK (length(display_name_norm) >= 1),
    -- Private admin JSON object of short string attributes (validated by agentch.people); NULL = none.
    attributes_json TEXT CHECK (attributes_json IS NULL OR length(attributes_json) <= 4096),
    -- 1, 2, ... incremented by every admin update (optimistic expected_revision of the admin API).
    revision INTEGER NOT NULL CHECK (revision >= 1),
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    created_by_token_id INTEGER REFERENCES api_tokens(id)
);
CREATE UNIQUE INDEX IF NOT EXISTS people_display_name ON people(display_name_norm);
CREATE TRIGGER IF NOT EXISTS people_update_guard BEFORE UPDATE ON people
WHEN NEW.id IS NOT OLD.id OR NEW.person_id IS NOT OLD.person_id OR NEW.created_at_ms IS NOT OLD.created_at_ms
     OR NEW.created_by_token_id IS NOT OLD.created_by_token_id OR NEW.revision IS NOT OLD.revision + 1
BEGIN SELECT RAISE(ABORT, 'a person keeps its id and each update increments its revision by one'); END;
CREATE TABLE IF NOT EXISTS recording_speaker_people (
    recording_id TEXT NOT NULL,
    label TEXT NOT NULL,
    -- Copy of the slot's speaker_id at link time (checked on insert): the link names one exact slot.
    speaker_id TEXT NOT NULL,
    person_id TEXT NOT NULL REFERENCES people(person_id),
    linked_at_ms INTEGER NOT NULL,
    linked_by_token_id INTEGER REFERENCES api_tokens(id),
    PRIMARY KEY (recording_id, label),
    -- One slot per person per recording: merge split slots by segment reassignment first.
    UNIQUE (recording_id, person_id),
    FOREIGN KEY (recording_id, label) REFERENCES recording_speakers(recording_id, label) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS recording_speaker_people_person ON recording_speaker_people(person_id);
CREATE TRIGGER IF NOT EXISTS recording_speaker_people_no_update BEFORE UPDATE ON recording_speaker_people
BEGIN SELECT RAISE(ABORT, 'a person link is never updated; unlink and link again'); END;
CREATE TRIGGER IF NOT EXISTS recording_speaker_people_guard BEFORE INSERT ON recording_speaker_people
WHEN NOT EXISTS (SELECT 1 FROM recording_speakers AS sp WHERE sp.recording_id = NEW.recording_id
                 AND sp.label = NEW.label AND sp.speaker_id = NEW.speaker_id)
     OR EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = NEW.recording_id)
BEGIN SELECT RAISE(ABORT, 'a person link needs the existing speaker slot of this recording'); END;
CREATE TRIGGER IF NOT EXISTS recording_speaker_people_mutation_insert AFTER INSERT ON recording_speaker_people
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (NEW.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
CREATE TRIGGER IF NOT EXISTS recording_speaker_people_mutation_delete AFTER DELETE ON recording_speaker_people
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (OLD.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
"""

SCHEMA += PEOPLE_SCHEMA

# Schema 18: admin-granted, revocable intents to use one human-confirmed speaker span as a future voice reference
# (Issue #66, see agentch.voice_reference_intents and docs/voice-reference-intents.md). Default off
# (AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED). A row authorizes ONE exact centisecond span of ONE segment for ONE
# linked person; it holds ids, offsets, revisions and timestamps only: no audio, text, names or vectors, and
# nothing reads audio or extracts a vector. The guard re-checks the live facts on insert. The identity and span
# are immutable; the only change is one terminal end (ended_reason), set by an explicit revoke or by the
# triggers below when a fact the intent depends on changes. Those triggers are scoped to the exact link, person,
# segment, audio file or recording, so other spans are untouched; an ended intent is never reactivated (a new
# grant needs a new preflight token, and every token is UNIQUE). Rows are deleted with their person (explicit
# deletion) and their segment (explicit erasure; ON DELETE CASCADE as a backstop). Every insert, update and delete
# bumps the recording's transcript_mutations counter, so an earlier erasure preview or intent preflight goes stale.
VOICE_REFERENCE_ENDED_REASONS = (
    "revoked", "link_removed", "person_changed", "segment_revised", "segment_speaker_changed", "segment_overlap",
    "audio_deleted", "audio_retention_changed",
)
VOICE_REFERENCE_INTENT_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS voice_reference_intents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    -- Stable opaque id ('vri_' + 32 hex), random, never derived from content.
    intent_id TEXT NOT NULL UNIQUE CHECK (length(intent_id) = 36 AND intent_id GLOB 'vri_*'),
    -- The preflight fingerprint the grant matched. UNIQUE: a replayed grant finds this row and is never
    -- re-inserted, so a revoked or invalidated grant cannot come back through a stale request.
    preflight_token TEXT NOT NULL UNIQUE CHECK (length(preflight_token) = 68 AND preflight_token GLOB 'vrp_*'),
    person_id TEXT NOT NULL REFERENCES people(person_id) ON DELETE CASCADE,
    person_revision INTEGER NOT NULL CHECK (person_revision >= 1),
    recording_id TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    label TEXT NOT NULL,
    speaker_id TEXT NOT NULL,
    -- linked_at_ms of the slot link in force at grant (the link row itself is never updated).
    link_linked_at_ms INTEGER NOT NULL,
    segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    chunk_id INTEGER NOT NULL,
    segment_start_ms INTEGER NOT NULL,
    segment_end_ms INTEGER NOT NULL,
    -- Latest segment_revisions.version at grant (0 = never revised).
    source_revision_version INTEGER NOT NULL CHECK (source_revision_version >= 0),
    original_audio_file_id INTEGER NOT NULL,
    chunk_audio_file_id INTEGER NOT NULL,
    -- Centiseconds on the original recording timeline: 1 cs = 10 ms = 160 samples at 16 kHz. The length bounds
    -- equal the bounded extractor's 3..15 s (agentch.voice_embedding).
    start_cs INTEGER NOT NULL CHECK (start_cs >= 0),
    end_cs INTEGER NOT NULL,
    audio_expires_at_ms INTEGER NOT NULL,
    granted_at_ms INTEGER NOT NULL,
    granted_by_token_id INTEGER REFERENCES api_tokens(id),
    -- NULL = not ended. Set once, never cleared.
    ended_reason TEXT CHECK (ended_reason IS NULL OR ended_reason IN
        ({", ".join(f"'{r}'" for r in VOICE_REFERENCE_ENDED_REASONS)})),
    revoked_at_ms INTEGER,
    revoked_by_token_id INTEGER REFERENCES api_tokens(id),
    CHECK (end_cs - start_cs BETWEEN 300 AND 1500),
    CHECK ((revoked_at_ms IS NOT NULL) = (ended_reason IS 'revoked'))
);
CREATE UNIQUE INDEX IF NOT EXISTS voice_reference_intents_one_active ON voice_reference_intents(segment_id)
    WHERE ended_reason IS NULL;
CREATE INDEX IF NOT EXISTS voice_reference_intents_recording ON voice_reference_intents(recording_id, label);
CREATE INDEX IF NOT EXISTS voice_reference_intents_person ON voice_reference_intents(person_id);
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_guard BEFORE INSERT ON voice_reference_intents
WHEN NEW.ended_reason IS NOT NULL OR NEW.revoked_at_ms IS NOT NULL
     OR NOT EXISTS (SELECT 1 FROM people AS p WHERE p.person_id = NEW.person_id AND p.revision = NEW.person_revision)
     OR NOT EXISTS (SELECT 1 FROM recording_speaker_people AS l JOIN recording_speakers AS sp
                        ON sp.recording_id = l.recording_id AND sp.label = l.label AND sp.speaker_id = l.speaker_id
                    WHERE l.recording_id = NEW.recording_id AND l.label = NEW.label AND l.speaker_id = NEW.speaker_id
                          AND l.person_id = NEW.person_id AND l.linked_at_ms = NEW.link_linked_at_ms)
     OR NOT EXISTS (SELECT 1 FROM segments AS s WHERE s.id = NEW.segment_id AND s.recording_id = NEW.recording_id
                    AND s.chunk_id = NEW.chunk_id AND s.speaker_label = NEW.label AND s.start_ms = NEW.segment_start_ms
                    AND s.end_ms = NEW.segment_end_ms AND s.start_ms <= NEW.start_cs * 10
                    AND NEW.end_cs * 10 <= s.end_ms)
     OR NEW.source_revision_version IS NOT (SELECT COALESCE(MAX(x.version), 0) FROM segment_revisions AS x
                                            WHERE x.segment_id = NEW.segment_id)
     OR NOT EXISTS (SELECT 1 FROM recordings AS r WHERE r.id = NEW.recording_id AND r.status = 'transcribed'
                    AND r.content_sha256 = NEW.content_sha256 AND r.audio_purged_at_ms IS NULL
                    AND r.audio_expires_at_ms = NEW.audio_expires_at_ms)
     OR NOT EXISTS (SELECT 1 FROM audio_files AS f WHERE f.id = NEW.original_audio_file_id
                    AND f.recording_id = NEW.recording_id AND f.kind = 'original' AND f.deleted_at_ms IS NULL)
     OR NOT EXISTS (SELECT 1 FROM audio_files AS f JOIN chunks AS c ON c.audio_file_id = f.id
                    WHERE f.id = NEW.chunk_audio_file_id AND c.id = NEW.chunk_id AND f.recording_id = NEW.recording_id
                    AND f.kind = 'chunk' AND f.deleted_at_ms IS NULL)
     OR EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = NEW.recording_id)
BEGIN SELECT RAISE(ABORT, 'a voice reference intent needs the live linked slot, segment, revision and retained audio'); END;
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_end_only BEFORE UPDATE ON voice_reference_intents
WHEN OLD.ended_reason IS NOT NULL OR NEW.ended_reason IS NULL
     OR NEW.id IS NOT OLD.id OR NEW.intent_id IS NOT OLD.intent_id OR NEW.preflight_token IS NOT OLD.preflight_token
     OR NEW.person_id IS NOT OLD.person_id OR NEW.person_revision IS NOT OLD.person_revision
     OR NEW.recording_id IS NOT OLD.recording_id OR NEW.content_sha256 IS NOT OLD.content_sha256
     OR NEW.label IS NOT OLD.label OR NEW.speaker_id IS NOT OLD.speaker_id
     OR NEW.link_linked_at_ms IS NOT OLD.link_linked_at_ms OR NEW.segment_id IS NOT OLD.segment_id
     OR NEW.chunk_id IS NOT OLD.chunk_id OR NEW.segment_start_ms IS NOT OLD.segment_start_ms
     OR NEW.segment_end_ms IS NOT OLD.segment_end_ms OR NEW.source_revision_version IS NOT OLD.source_revision_version
     OR NEW.original_audio_file_id IS NOT OLD.original_audio_file_id
     OR NEW.chunk_audio_file_id IS NOT OLD.chunk_audio_file_id OR NEW.start_cs IS NOT OLD.start_cs
     OR NEW.end_cs IS NOT OLD.end_cs OR NEW.audio_expires_at_ms IS NOT OLD.audio_expires_at_ms
     OR NEW.granted_at_ms IS NOT OLD.granted_at_ms OR NEW.granted_by_token_id IS NOT OLD.granted_by_token_id
BEGIN SELECT RAISE(ABORT, 'a voice reference intent only changes by one terminal end'); END;
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_mutation_insert AFTER INSERT ON voice_reference_intents
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (NEW.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_mutation_update AFTER UPDATE ON voice_reference_intents
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (NEW.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_mutation_delete AFTER DELETE ON voice_reference_intents
BEGIN INSERT INTO transcript_mutations (recording_id, counter) VALUES (OLD.recording_id, 1)
      ON CONFLICT (recording_id) DO UPDATE SET counter = counter + 1; END;
-- Scoped invalidation: each trigger ends only the active intents bound to the changed link, person, segment,
-- audio file or recording.
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_on_unlink AFTER DELETE ON recording_speaker_people
BEGIN UPDATE voice_reference_intents SET ended_reason = 'link_removed'
      WHERE recording_id = OLD.recording_id AND label = OLD.label AND ended_reason IS NULL; END;
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_on_person_update AFTER UPDATE ON people
WHEN NEW.revision IS NOT OLD.revision  -- people_update_guard makes every update increment the revision
BEGIN UPDATE voice_reference_intents SET ended_reason = 'person_changed'
      WHERE person_id = OLD.person_id AND ended_reason IS NULL; END;
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_on_revision AFTER INSERT ON segment_revisions
BEGIN UPDATE voice_reference_intents SET ended_reason = 'segment_revised'
      WHERE segment_id = NEW.segment_id AND ended_reason IS NULL; END;
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_on_segment_speaker AFTER UPDATE OF speaker_label ON segments
WHEN NEW.speaker_label IS NOT OLD.speaker_label
BEGIN UPDATE voice_reference_intents SET ended_reason = 'segment_speaker_changed'
      WHERE segment_id = OLD.id AND ended_reason IS NULL; END;
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_on_segment_insert AFTER INSERT ON segments
BEGIN UPDATE voice_reference_intents SET ended_reason = 'segment_overlap'
      WHERE recording_id = NEW.recording_id AND ended_reason IS NULL
            AND segment_start_ms < NEW.end_ms AND segment_end_ms > NEW.start_ms; END;
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_on_purge AFTER UPDATE OF audio_purged_at_ms ON recordings
WHEN NEW.audio_purged_at_ms IS NOT NULL
BEGIN UPDATE voice_reference_intents SET ended_reason = 'audio_deleted'
      WHERE recording_id = NEW.id AND ended_reason IS NULL; END;
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_on_expiry_change AFTER UPDATE OF audio_expires_at_ms ON recordings
WHEN NEW.audio_expires_at_ms IS NOT OLD.audio_expires_at_ms
BEGIN UPDATE voice_reference_intents SET ended_reason = 'audio_retention_changed'
      WHERE recording_id = NEW.id AND ended_reason IS NULL; END;
CREATE TRIGGER IF NOT EXISTS voice_reference_intents_on_audio_delete AFTER UPDATE OF deleted_at_ms ON audio_files
WHEN NEW.deleted_at_ms IS NOT NULL
BEGIN UPDATE voice_reference_intents SET ended_reason = 'audio_deleted'
      WHERE (original_audio_file_id = NEW.id OR chunk_audio_file_id = NEW.id) AND ended_reason IS NULL; END;
"""

SCHEMA += VOICE_REFERENCE_INTENT_SCHEMA

# Schema 19: private per-block content commitments of streamed speech chunks (Issue #66, see
# agentch.chunk_block_commitments and docs/wav-block-commitments.md). Written only by the opt-in worker capture
# (Settings.wav_block_commitments_enabled, default off), only for a chunk written by the streaming worker into its
# own generation directory, and only in the same lease-fenced transaction that registers the chunk. Holds the
# chunk's identity, the commitment context fields and the encoded digests: no audio, text, names or vectors.
# Nothing reads it for search, views, API, CLI or MCP, and a digest is never an identity. Rows are immutable. They
# are deleted with their audio: when the chunk file is marked deleted, when the recording's audio is purged (and
# by the retention run for every expired recording, see agentch.retention), on recording-wide transcript erasure,
# and, scoped to the erased segment's chunk, on segment erasure. The guard refuses a row that does not match the
# live pending chunk, its live file and its exact generation path, or whose generation is not the running claim.
# The length bound equals agentch.wav_block_commitments.MAX_ENCODED_BYTES (26-byte head + 64,800 digests).
CHUNK_BLOCK_COMMITMENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunk_block_commitments (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    audio_file_id INTEGER NOT NULL UNIQUE REFERENCES audio_files(id) ON DELETE CASCADE,
    -- Copies of the chunk's identity at registration (checked on insert); together with the generation they are
    -- the commitment context (agentch.chunk_block_commitments.ChunkCommitmentContext).
    recording_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (typeof(chunk_index) = 'integer' AND chunk_index >= 0),
    start_ms INTEGER NOT NULL CHECK (typeof(start_ms) = 'integer' AND start_ms >= 0),
    end_ms INTEGER NOT NULL CHECK (typeof(end_ms) = 'integer' AND end_ms > start_ms),
    -- The claim that wrote the chunk; equal to the generation directory in relative_path.
    lease_generation INTEGER NOT NULL CHECK (typeof(lease_generation) = 'integer' AND lease_generation >= 0),
    relative_path TEXT NOT NULL,
    context_version INTEGER NOT NULL CHECK (context_version = 1),
    -- 16 kHz: one millisecond is exactly 16 samples.
    total_samples INTEGER NOT NULL CHECK (total_samples = end_ms * 16 - start_ms * 16
                                          AND total_samples BETWEEN 1 AND 1036800000),
    block_samples INTEGER NOT NULL CHECK (block_samples BETWEEN 16000 AND 64000),
    -- BlockCommitments.encode(): exactly one 32-byte digest per block after the 26-byte head.
    commitments BLOB NOT NULL CHECK (typeof(commitments) = 'blob'
        AND length(commitments) = 26 + 32 * ((total_samples + block_samples - 1) / block_samples)
        AND length(commitments) <= 2073626),
    created_at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS chunk_block_commitments_recording ON chunk_block_commitments(recording_id, chunk_index);
CREATE TRIGGER IF NOT EXISTS chunk_block_commitments_no_update BEFORE UPDATE ON chunk_block_commitments
BEGIN SELECT RAISE(ABORT, 'chunk_block_commitments rows are immutable'); END;
CREATE TRIGGER IF NOT EXISTS chunk_block_commitments_guard BEFORE INSERT ON chunk_block_commitments
WHEN NOT EXISTS (SELECT 1 FROM chunks AS c JOIN audio_files AS f ON f.id = c.audio_file_id
                 WHERE c.id = NEW.chunk_id AND c.recording_id = NEW.recording_id AND c.chunk_index = NEW.chunk_index
                       AND c.start_ms = NEW.start_ms AND c.end_ms = NEW.end_ms AND c.status = 'pending'
                       AND f.id = NEW.audio_file_id AND f.recording_id = NEW.recording_id AND f.kind = 'chunk'
                       AND f.deleted_at_ms IS NULL AND f.relative_path = NEW.relative_path)
     OR NEW.relative_path IS NOT ('chunks/' || NEW.recording_id || '/generation-' || NEW.lease_generation || '/'
                                  || printf('%04d', NEW.chunk_index) || '.wav')
     OR NOT EXISTS (SELECT 1 FROM jobs WHERE recording_id = NEW.recording_id AND status = 'running'
                    AND lease_generation = NEW.lease_generation)
     OR NOT EXISTS (SELECT 1 FROM recordings WHERE id = NEW.recording_id AND audio_purged_at_ms IS NULL)
     OR EXISTS (SELECT 1 FROM transcript_erasures WHERE recording_id = NEW.recording_id)
     OR EXISTS (SELECT 1 FROM segment_erasures WHERE recording_id = NEW.recording_id)
BEGIN SELECT RAISE(ABORT, 'block commitments need the live pending streamed chunk of the running claim'); END;
CREATE TRIGGER IF NOT EXISTS chunk_block_commitments_on_audio_delete AFTER UPDATE OF deleted_at_ms ON audio_files
WHEN NEW.deleted_at_ms IS NOT NULL
BEGIN DELETE FROM chunk_block_commitments WHERE audio_file_id = NEW.id; END;
CREATE TRIGGER IF NOT EXISTS chunk_block_commitments_on_purge AFTER UPDATE OF audio_purged_at_ms ON recordings
WHEN NEW.audio_purged_at_ms IS NOT NULL
BEGIN DELETE FROM chunk_block_commitments WHERE recording_id = NEW.id; END;
CREATE TRIGGER IF NOT EXISTS chunk_block_commitments_on_transcript_erasure AFTER INSERT ON transcript_erasures
BEGIN DELETE FROM chunk_block_commitments WHERE recording_id = NEW.recording_id; END;
-- A tombstone without a chunk index (a manifest reservation for a segment absent here) cannot be scoped, so it
-- removes every commitment of the recording.
CREATE TRIGGER IF NOT EXISTS chunk_block_commitments_on_segment_erasure AFTER INSERT ON segment_erasures
BEGIN DELETE FROM chunk_block_commitments
      WHERE recording_id = NEW.recording_id AND (NEW.chunk_index IS NULL OR chunk_index = NEW.chunk_index); END;
"""

SCHEMA += CHUNK_BLOCK_COMMITMENT_SCHEMA

# Schema 20: opt-in incremental transcript feed for one personal assistant (see agentch.transcript_feed and
# docs/transcript-feed.md). Default off: nothing serves these tables unless AGENTCH_TRANSCRIPT_FEED_ENABLED is set
# and the separate `agentch serve-feed` process runs.
#
# transcript_feed_events is the durable completion cursor: one row per recording, appended by the trigger below in
# the same transaction that sets recordings.status to 'transcribed' (the worker writes the segments, speaker labels,
# tasks and that status together), so a rolled-back finalization leaves no event and a committed one always has one.
# SQLite serializes writers (BEGIN IMMEDIATE), so commit order equals seq order and a reader never sees a lower seq
# appear behind a higher one. Rows hold ids and the completion time only, never text: readers hydrate the current
# text from segments at read time, so an erased or corrected transcript is never served from a copy. Rows are
# immutable and never deleted; recording_id has no foreign key, so a missing recording is reported, not hidden.
#
# transcript_feed_credentials holds the feed's own bearer credentials (SHA-256 digests only), separate from
# api_tokens, so no ingest/read/admin token can read the feed and no feed credential can call any other route. At
# most one credential is active (one personal assistant). The insert guard pins baseline_seq to the feed head at
# creation, so a new credential never receives transcripts completed before it existed (no backfill).
#
# transcript_feed_meta holds one random feed id, created once per archive. Cursors carry it, so a cursor from
# another archive is refused instead of being misread.
#
# Each event also gets a random event_id in the same trigger. Cursors carry the event_id of the seq they name and a
# read refuses a cursor whose seq now holds another event (or none): restoring an older backup and completing other
# recordings can refill the same seq numbers, and the seq alone would then silently skip those events. The event_id
# is also the stable source id the reader keys its summaries on.
#
# transcript_feed_source_versions holds one random version id per recording that has an event. The triggers below
# replace it with a fresh random value in the same transaction as every change to what the feed delivers for that
# recording: segments inserted, deleted (segment or recording-wide erasure) or reassigned to another speaker slot,
# corrections and clears, speaker slots and their names, the owner marker, confirmed-person links and those people's
# names, chunk-local speakers, the stored clock (admin clock corrections), the recording status, its transcription
# facts and a recording-wide erasure. A reader compares the version it stored with its summary against the current
# one (agentch.transcript_feed.read_validity). The value is random, not a counter and not derived from content, so
# it reveals nothing about the text and a restored older copy can never hand out a version the reader saw for
# different content. Changing it more often than needed is safe (the reader only re-reads); missing a change is not.
TRANSCRIPT_FEED_SCHEMA = """
CREATE TABLE IF NOT EXISTS transcript_feed_meta (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    feed_id TEXT NOT NULL UNIQUE CHECK (length(feed_id) = 36 AND feed_id GLOB 'tff_*')
);
INSERT OR IGNORE INTO transcript_feed_meta (singleton, feed_id) VALUES (1, 'tff_' || lower(hex(randomblob(16))));
CREATE TRIGGER IF NOT EXISTS transcript_feed_meta_no_update BEFORE UPDATE ON transcript_feed_meta
BEGIN SELECT RAISE(ABORT, 'transcript_feed_meta is immutable'); END;
CREATE TRIGGER IF NOT EXISTS transcript_feed_meta_no_delete BEFORE DELETE ON transcript_feed_meta
BEGIN SELECT RAISE(ABORT, 'transcript_feed_meta is immutable'); END;
CREATE TABLE IF NOT EXISTS transcript_feed_events (
    -- AUTOINCREMENT: a committed seq is never handed out again in this archive.
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    recording_id TEXT NOT NULL UNIQUE,
    -- recordings.transcribed_at_ms of the completing update (server clock); NULL when that update set none.
    completed_at_ms INTEGER,
    -- Random identity of this event ('tfe_' + 32 hex), assigned by the trigger below; never derived from content.
    event_id TEXT NOT NULL UNIQUE CHECK (length(event_id) = 36 AND event_id GLOB 'tfe_*')
);
CREATE TRIGGER IF NOT EXISTS transcript_feed_events_no_update BEFORE UPDATE ON transcript_feed_events
BEGIN SELECT RAISE(ABORT, 'transcript_feed_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS transcript_feed_events_no_delete BEFORE DELETE ON transcript_feed_events
BEGIN SELECT RAISE(ABORT, 'transcript_feed_events is append-only'); END;
CREATE TABLE IF NOT EXISTS transcript_feed_source_versions (
    recording_id TEXT PRIMARY KEY,
    -- Random ('tfv_' + 32 hex); replaced, never derived from content, by the transcript_feed_version_* triggers.
    version_id TEXT NOT NULL CHECK (length(version_id) = 36 AND version_id GLOB 'tfv_*')
);
CREATE TRIGGER IF NOT EXISTS transcript_feed_source_versions_needs_event
BEFORE INSERT ON transcript_feed_source_versions
WHEN NOT EXISTS (SELECT 1 FROM transcript_feed_events WHERE recording_id = NEW.recording_id)
BEGIN SELECT RAISE(ABORT, 'a source version belongs to a recording with a feed event'); END;
CREATE TRIGGER IF NOT EXISTS transcript_feed_source_versions_replace_only
BEFORE UPDATE ON transcript_feed_source_versions
WHEN NEW.recording_id IS NOT OLD.recording_id OR NEW.version_id IS OLD.version_id
BEGIN SELECT RAISE(ABORT, 'a source version only changes to a new value'); END;
CREATE TRIGGER IF NOT EXISTS transcript_feed_source_versions_no_delete
BEFORE DELETE ON transcript_feed_source_versions
BEGIN SELECT RAISE(ABORT, 'source versions are never deleted'); END;
CREATE TRIGGER IF NOT EXISTS transcript_feed_events_on_transcribed AFTER UPDATE OF status ON recordings
WHEN NEW.status = 'transcribed' AND OLD.status IS NOT 'transcribed'
BEGIN INSERT OR IGNORE INTO transcript_feed_events (recording_id, completed_at_ms, event_id)
      VALUES (NEW.id, NEW.transcribed_at_ms, 'tfe_' || lower(hex(randomblob(16))));
      INSERT OR IGNORE INTO transcript_feed_source_versions (recording_id, version_id)
      VALUES (NEW.id, 'tfv_' || lower(hex(randomblob(16)))); END;
""" + "".join(
    f"CREATE TRIGGER IF NOT EXISTS transcript_feed_version_{name} {when}\n"
    "BEGIN UPDATE transcript_feed_source_versions SET version_id = 'tfv_' || lower(hex(randomblob(16)))\n"
    f"      WHERE recording_id {target}; END;\n"
    for name, when, target in (
        ("segment_insert", "AFTER INSERT ON segments", "= NEW.recording_id"),
        ("segment_delete", "AFTER DELETE ON segments", "= OLD.recording_id"),
        ("segment_speaker", "AFTER UPDATE OF speaker_label ON segments WHEN NEW.speaker_label IS NOT OLD.speaker_label",
         "= NEW.recording_id"),
        ("revision_insert", "AFTER INSERT ON segment_revisions", "= NEW.recording_id"),
        ("revision_delete", "AFTER DELETE ON segment_revisions", "= OLD.recording_id"),
        ("segment_erasure", "AFTER INSERT ON segment_erasures", "= NEW.recording_id"),
        ("transcript_erasure", "AFTER INSERT ON transcript_erasures", "= NEW.recording_id"),
        ("speaker_insert", "AFTER INSERT ON recording_speakers", "= NEW.recording_id"),
        ("speaker_delete", "AFTER DELETE ON recording_speakers", "= OLD.recording_id"),
        ("speaker_update",
         "AFTER UPDATE ON recording_speakers WHEN NEW.display_name IS NOT OLD.display_name "
         "OR NEW.is_self IS NOT OLD.is_self OR NEW.speaker_id IS NOT OLD.speaker_id OR NEW.label IS NOT OLD.label "
         "OR NEW.recording_id IS NOT OLD.recording_id",
         "IN (NEW.recording_id, OLD.recording_id)"),
        ("person_link_insert", "AFTER INSERT ON recording_speaker_people", "= NEW.recording_id"),
        ("person_link_delete", "AFTER DELETE ON recording_speaker_people", "= OLD.recording_id"),
        ("person_name", "AFTER UPDATE OF display_name ON people WHEN NEW.display_name IS NOT OLD.display_name",
         "IN (SELECT recording_id FROM recording_speaker_people WHERE person_id = NEW.person_id)"),
        ("chunk_speaker_insert", "AFTER INSERT ON segment_chunk_speakers", "= NEW.recording_id"),
        ("chunk_speaker_delete", "AFTER DELETE ON segment_chunk_speakers", "= OLD.recording_id"),
        ("recording",
         "AFTER UPDATE ON recordings WHEN NEW.status IS NOT OLD.status "
         "OR NEW.transcribed_at_ms IS NOT OLD.transcribed_at_ms OR NEW.duration_ms IS NOT OLD.duration_ms "
         "OR NEW.speech_ms IS NOT OLD.speech_ms OR NEW.diarization_status IS NOT OLD.diarization_status "
         "OR NEW.transcription_provider IS NOT OLD.transcription_provider "
         "OR NEW.transcription_model IS NOT OLD.transcription_model OR NEW.clock_revision IS NOT OLD.clock_revision "
         "OR NEW.clock_start_at_ms IS NOT OLD.clock_start_at_ms OR NEW.clock_start_input IS NOT OLD.clock_start_input "
         "OR NEW.clock_end_at_ms IS NOT OLD.clock_end_at_ms",
         "= NEW.id"),
    )
) + """
CREATE TABLE IF NOT EXISTS transcript_feed_credentials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    -- Stable opaque id ('tfk_' + 32 hex), random, never derived from the secret.
    credential_id TEXT NOT NULL UNIQUE CHECK (length(credential_id) = 36 AND credential_id GLOB 'tfk_*'),
    name TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND 64),
    token_sha256 TEXT NOT NULL UNIQUE CHECK (length(token_sha256) = 64),
    -- Feed head (MAX(seq), 0 when empty) when the first credential of a rotation chain was created; cursors below
    -- it are refused. A rotated credential inherits its predecessor's value, so the reader's saved cursor stays
    -- valid and nothing completed between activation and the rotation is skipped.
    baseline_seq INTEGER NOT NULL CHECK (baseline_seq >= 0),
    -- Constant column for the one-active-credential index below.
    slot INTEGER NOT NULL DEFAULT 1 CHECK (slot = 1),
    created_at_ms INTEGER NOT NULL,
    revoked_at_ms INTEGER,
    -- The credential this one replaced in one rotation transaction (agentch.transcript_feed.rotate_credential);
    -- NULL for a fresh activation. UNIQUE: a credential is rotated at most once.
    rotated_from_credential_id TEXT UNIQUE
);
CREATE UNIQUE INDEX IF NOT EXISTS transcript_feed_credentials_one_active ON transcript_feed_credentials(slot)
    WHERE revoked_at_ms IS NULL;
-- A fresh credential starts at the current head (no backfill). A rotated one keeps the baseline of the credential it
-- replaced, and only when that credential was revoked by the same rotation (same instant, never rotated before).
CREATE TRIGGER IF NOT EXISTS transcript_feed_credentials_baseline BEFORE INSERT ON transcript_feed_credentials
WHEN NEW.revoked_at_ms IS NOT NULL
     OR (NEW.rotated_from_credential_id IS NULL
         AND NEW.baseline_seq IS NOT (SELECT COALESCE(MAX(seq), 0) FROM transcript_feed_events))
     OR (NEW.rotated_from_credential_id IS NOT NULL
         AND NOT EXISTS (SELECT 1 FROM transcript_feed_credentials AS p
                         WHERE p.credential_id = NEW.rotated_from_credential_id AND p.baseline_seq = NEW.baseline_seq
                               AND p.revoked_at_ms IS NOT NULL AND p.revoked_at_ms = NEW.created_at_ms))
BEGIN SELECT RAISE(ABORT, 'a feed credential starts at the current feed head or inherits a rotated baseline'); END;
CREATE TRIGGER IF NOT EXISTS transcript_feed_credentials_revoke_only BEFORE UPDATE ON transcript_feed_credentials
WHEN OLD.revoked_at_ms IS NOT NULL OR NEW.revoked_at_ms IS NULL
     OR NEW.id IS NOT OLD.id OR NEW.credential_id IS NOT OLD.credential_id OR NEW.name IS NOT OLD.name
     OR NEW.token_sha256 IS NOT OLD.token_sha256 OR NEW.baseline_seq IS NOT OLD.baseline_seq
     OR NEW.slot IS NOT OLD.slot OR NEW.created_at_ms IS NOT OLD.created_at_ms
     OR NEW.rotated_from_credential_id IS NOT OLD.rotated_from_credential_id
BEGIN SELECT RAISE(ABORT, 'a feed credential only changes by one revocation'); END;
CREATE TRIGGER IF NOT EXISTS transcript_feed_credentials_no_delete BEFORE DELETE ON transcript_feed_credentials
BEGIN SELECT RAISE(ABORT, 'feed credentials are revoked, never deleted'); END;
"""

SCHEMA += TRANSCRIPT_FEED_SCHEMA


def connect(db_path: Path) -> sqlite3.Connection:
    # check_same_thread=False: FastAPI may open and close a request's connection on
    # different threadpool threads. A connection is still never used concurrently.
    return _configure(sqlite3.connect(db_path, timeout=30.0, isolation_level=None, check_same_thread=False))


def connect_existing(db_path: Path) -> sqlite3.Connection:
    """Like connect(), but opens read-write without ever creating the database file (mode=rw).

    For callers that must not bootstrap an archive, e.g. the dedicated retention scheduler: a file
    removed between a precondition check and the open fails instead of yielding an empty database.
    """
    uri = f"{Path(db_path).absolute().as_uri()}?mode=rw"
    return _configure(
        sqlite3.connect(uri, uri=True, timeout=30.0, isolation_level=None, check_same_thread=False)
    )


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    """Opens an existing archive strictly read-only (SQLite mode=ro): no file is created and no write can succeed.

    For read-only services such as the transcript feed (agentch.api.feed). Unlike connect(), it sets no
    write-side pragma (no foreign_keys, no journal_mode): the writer processes own the schema and the WAL mode.
    busy_timeout only lets a read wait for a writer's WAL recovery instead of failing at once. A read-only
    connection can read a WAL archive while its -wal and -shm files exist or can be created next to it (SQLite
    3.22+), which holds for the archive directory owned by the service user.
    """
    uri = f"{Path(db_path).absolute().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=30.0, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def _configure(conn: sqlite3.Connection) -> sqlite3.Connection:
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
    """Upgrades a version-1 to -19 database to 20 in place, one version step at a time, in one transaction.

    Runs before SCHEMA so its CREATE IF NOT EXISTS is a no-op for existing tables.
    A table that does not exist yet is skipped; SCHEMA then creates it with the
    current columns.
    """
    if not _table_exists(conn, "schema_meta"):
        return
    peek = conn.execute("SELECT version FROM schema_meta").fetchone()
    if peek is None:
        return
    rebuild = peek["version"] < 10
    if rebuild:
        # The 9 -> 10 table rebuild drops and renames tables that others reference; foreign key
        # enforcement can only be switched outside a transaction. Rows are copied verbatim.
        conn.execute("PRAGMA foreign_keys = OFF")
    try:
        _migrate_steps(conn)
    finally:
        if rebuild:
            conn.execute("PRAGMA foreign_keys = ON")


def _migrate_steps(conn: sqlite3.Connection) -> None:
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
        if version == 9:
            # 9 -> 10: AUTOINCREMENT ids (see AUTOINCREMENT_TABLES). Every trigger and view is dropped
            # first so no body names a table mid-rebuild, then every trigger, view and index (app or
            # custom) is recreated verbatim from its stored DDL in this same transaction: the commit
            # never leaves protections absent. segment_erasures is new and starts empty: no existing
            # segment is treated as erased.
            saved = conn.execute(
                "SELECT type, name, sql FROM sqlite_master WHERE type IN ('trigger', 'view', 'index') "
                "AND sql IS NOT NULL ORDER BY CASE type WHEN 'index' THEN 0 WHEN 'view' THEN 1 ELSE 2 END, rowid"
            ).fetchall()
            for kind, name, _ in saved:
                if kind in ("trigger", "view"):
                    identifier = '"' + name.replace('"', '""') + '"'
                    conn.execute(f"DROP {kind.upper()} {identifier}")
            for table in AUTOINCREMENT_TABLES:
                _rebuild_with_autoincrement(conn, table)
            for kind, name, sql in saved:
                exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = ? AND name = ?", (kind, name)
                ).fetchone()
                if exists is None:
                    conn.execute(sql)
            restored = {(r[0], r[1]) for r in conn.execute("SELECT type, name FROM sqlite_master")}
            if any((kind, name) not in restored for kind, name, _ in saved):
                raise RuntimeError("schema 10 upgrade could not restore every trigger, view and index")
            # Unlike executescript(), execute each complete definition without implicitly
            # committing. New schema and protections become visible with the version update.
            _execute_statements(conn, SCHEMA, "schema 10")
            if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise RuntimeError("schema 10 upgrade found foreign key violations; database left unchanged")
            version = 10
        if version == 10:
            # 10 -> 11 adds the empty streaming_analysis_checkpoints table and its cleanup triggers in
            # this transaction. No existing row changes; every job without a checkpoint simply runs
            # both streaming passes as before.
            _execute_statements(conn, CHECKPOINT_SCHEMA, "schema 11")
            version = 11
        if version == 11:
            # 11 -> 12 adds the empty task_cancellation_events log and its triggers in this transaction.
            # No existing row changes: every task has no event, so it stays active and every list,
            # follow-up and view is exactly as before the upgrade.
            _execute_statements(conn, CANCELLATION_SCHEMA, "schema 12")
            version = 12
        if version == 12:
            # 12 -> 13 adds the empty follow_up_ledger and its triggers in this transaction. No existing
            # row changes: nothing is staged by the upgrade, and polling is exactly as before.
            _execute_statements(conn, LEDGER_SCHEMA, "schema 13")
            version = 13
        if version == 13:
            # 13 -> 14 adds the empty transcript_comparisons table and its triggers in this transaction. No
            # existing row changes; no comparison exists until an admin registers one explicitly.
            _execute_statements(conn, COMPARISON_SCHEMA, "schema 14")
            version = 14
        if version == 14:
            # 14 -> 15 adds the empty auday_async_tasks table and its trigger in this transaction. No existing
            # row changes; no task exists until a client uses the opt-in native async mode.
            _execute_statements(conn, AUDAY_ASYNC_SCHEMA, "schema 15")
            version = 15
        if version == 15:
            # 15 -> 16 adds the empty segment_chunk_speakers table and its triggers in this transaction. No
            # existing row changes: existing segments have no chunk-local speaker and every view is as before.
            _execute_statements(conn, CHUNK_SPEAKER_SCHEMA, "schema 16")
            version = 16
        if version == 16:
            # 16 -> 17 adds the empty people registry, the empty slot-to-person link table and their triggers in
            # this transaction. No existing row changes: no person exists and no slot is linked until an admin
            # does so explicitly, so every existing view and search response is as before.
            _execute_statements(conn, PEOPLE_SCHEMA, "schema 17")
            version = 17
        if version == 17:
            # 17 -> 18 adds the empty voice_reference_intents table and its triggers in this transaction. No
            # existing row changes: no intent exists until an admin grants one with the feature enabled.
            _execute_statements(conn, VOICE_REFERENCE_INTENT_SCHEMA, "schema 18")
            version = 18
        if version == 18:
            # 18 -> 19 adds the empty chunk_block_commitments table and its triggers in this transaction. No existing
            # row changes and nothing is backfilled: every chunk written before the upgrade (or while the capture is
            # off) stays without commitments, so a later enrollment step must treat it as unattested.
            _execute_statements(conn, CHUNK_BLOCK_COMMITMENT_SCHEMA, "schema 19")
            version = 19
        if version == 19:
            # 19 -> 20 adds the transcript feed tables and triggers in this transaction. No existing row changes and
            # nothing is backfilled: recordings transcribed before the upgrade get no feed event, so the opt-in feed
            # only ever delivers completions after the upgrade (and after its credential was created).
            _execute_statements(conn, TRANSCRIPT_FEED_SCHEMA, "schema 20")
            version = 20
        if version != row["version"]:
            conn.execute("UPDATE schema_meta SET version = ?", (version,))


def _execute_statements(conn: sqlite3.Connection, script: str, label: str) -> None:
    """Executes each complete statement of `script` inside the caller's transaction (no implicit commit)."""
    statement = ""
    for line in script.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            conn.execute(statement)
            statement = ""
    if statement.strip():
        raise RuntimeError(f"incomplete {label} definition")


def _rebuild_with_autoincrement(conn: sqlite3.Connection, table: str) -> None:
    """Recreates `table` from its own stored DDL with AUTOINCREMENT, keeping every row and rowid."""
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()
    if row is None:
        return  # SCHEMA creates it with AUTOINCREMENT
    sql = row["sql"]
    if re.search(r"\bAUTOINCREMENT\b", sql, re.IGNORECASE):
        return
    header = re.compile(
        r"^\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"`\[]?" + re.escape(table) + r"[\"`\]]?\s*\(", re.IGNORECASE
    )
    new_sql, headers = header.subn(f"CREATE TABLE {table}__v10 (", sql, count=1)
    new_sql, keys = re.subn(
        r"\bid\s+INTEGER\s+PRIMARY\s+KEY\b", "id INTEGER PRIMARY KEY AUTOINCREMENT", new_sql, count=1,
        flags=re.IGNORECASE,
    )
    if headers != 1 or keys != 1:
        raise RuntimeError(f"cannot upgrade table {table} to schema 10: unexpected definition")
    before = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    conn.execute(new_sql)
    old_cols = [(r[1], r[2], r[3], r[4], r[5]) for r in conn.execute(f"PRAGMA table_info({table})")]
    new_cols = [(r[1], r[2], r[3], r[4], r[5]) for r in conn.execute(f"PRAGMA table_info({table}__v10)")]
    if old_cols != new_cols:
        raise RuntimeError(f"cannot upgrade table {table} to schema 10: column definitions differ")
    conn.execute(f"INSERT INTO {table}__v10 SELECT * FROM {table}")  # same column order: same DDL
    copied = conn.execute(f"SELECT COUNT(*) FROM {table}__v10").fetchone()[0]
    differing = conn.execute(
        f"SELECT COUNT(*) FROM (SELECT rowid, * FROM {table} EXCEPT SELECT rowid, * FROM {table}__v10)"
    ).fetchone()[0]
    if copied != before or differing:
        raise RuntimeError(f"schema 10 upgrade of {table} did not copy every row verbatim")
    conn.execute(f"DROP TABLE {table}")
    conn.execute(f"ALTER TABLE {table}__v10 RENAME TO {table}")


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


@contextmanager
def read_snapshot(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """One consistent read-only snapshot without reserving the writer (unlike transaction()).

    BEGIN DEFERRED takes no write lock; under WAL the first read pins the snapshot, so concurrent
    writers neither block nor are blocked. PRAGMA query_only makes any write attempt inside fail
    (sqlite3.OperationalError), and the transaction always ends with ROLLBACK, so nothing a read
    computes (e.g. a date-based expiry) is ever persisted.
    """
    conn.execute("PRAGMA query_only = ON")
    try:
        conn.execute("BEGIN DEFERRED")
        try:
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()  # pin the snapshot now
            yield conn
        finally:
            conn.execute("ROLLBACK")
    finally:
        conn.execute("PRAGMA query_only = OFF")
