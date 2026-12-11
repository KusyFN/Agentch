"""A version-2 database with tasks upgrades in place: rows, reviews and citations survive, all open."""

from __future__ import annotations

import sqlite3

import pytest
from conftest import Harness

from agentch.config import Settings
from agentch.db import SCHEMA_VERSION

RECORDING_ID = "rec_" + "0" * 31 + "1"

# Verbatim copy of the version-2 DDL (commit fff87d1) for the tables the task queries touch.
# The other version-2 tables are created by init_db unchanged, as in a real upgrade.
_VERSION_2_DDL = """
CREATE TABLE schema_meta (version INTEGER NOT NULL);
CREATE TABLE api_tokens (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    scope TEXT NOT NULL CHECK (scope IN ('ingest', 'read', 'admin')),
    token_sha256 TEXT NOT NULL UNIQUE,
    created_at_ms INTEGER NOT NULL,
    revoked_at_ms INTEGER
);
CREATE TABLE recordings (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL CHECK (source IN ('auday', 'manual')),
    ingest_token_id INTEGER NOT NULL REFERENCES api_tokens(id),
    idempotency_key TEXT UNIQUE,
    content_sha256 TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    original_filename TEXT,
    client_model TEXT,
    client_recorded_at TEXT,
    recorded_at_trusted INTEGER NOT NULL CHECK (recorded_at_trusted IN (0, 1)),
    recorded_at_basis TEXT NOT NULL,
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
    transcribed_at_ms INTEGER
);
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

CREATE TABLE segments (
    id INTEGER PRIMARY KEY,
    recording_id TEXT NOT NULL REFERENCES recordings(id),
    chunk_id INTEGER NOT NULL REFERENCES chunks(id),
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL CHECK (end_ms >= start_ms),
    speaker_label TEXT CHECK (speaker_label IS NULL OR speaker_label GLOB '[A-Z]'),
    text TEXT NOT NULL,
    text_norm TEXT NOT NULL
);
CREATE TABLE recording_speakers (
    recording_id TEXT NOT NULL REFERENCES recordings(id),
    label TEXT NOT NULL CHECK (label GLOB '[A-Z]'),
    display_name TEXT,
    display_name_norm TEXT,
    name_updated_at_ms INTEGER,
    PRIMARY KEY (recording_id, label)
);
CREATE TABLE task_candidates (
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
    created_at_ms INTEGER NOT NULL
);
"""

# 2026-11-30 10:00 Asia/Tokyo; the harness clock is 2026-12-01 12:00 Asia/Tokyo.
_OCCURRED_AT_MS = 1_795_999_200_000
_THIRTY_DAYS_MS = 30 * 86_400_000


@pytest.fixture
def version_2_database(settings: Settings) -> None:
    """Synthetic version-2 data written before the app (and init_db) opens the database."""
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.db_path)
    try:
        conn.executescript(_VERSION_2_DDL)
        conn.executescript(
            f"""
            INSERT INTO schema_meta VALUES (2);
            INSERT INTO api_tokens VALUES (1, 'old-ingest', 'ingest', '{"a" * 64}', 0, NULL);
            INSERT INTO recordings (id, source, ingest_token_id, content_sha256, byte_size, recorded_at_trusted,
                recorded_at_basis, occurred_at_ms, received_at_ms, audio_expires_at_ms, status)
                VALUES ('{RECORDING_ID}', 'manual', 1, '{"b" * 64}', 1000, 1, 'client_recorded_at',
                        {_OCCURRED_AT_MS}, {_OCCURRED_AT_MS}, {_OCCURRED_AT_MS + _THIRTY_DAYS_MS}, 'transcribed');
            INSERT INTO audio_files VALUES (1, '{RECORDING_ID}', 'chunk', 'synthetic-a.wav',
                1000, 1795999200000, 1798591200000, NULL);
            INSERT INTO chunks VALUES (1, '{RECORDING_ID}', 0, 0, 6000, 1, 'transcribed', 1795999200000);
            INSERT INTO segments VALUES (7, '{RECORDING_ID}', 1, 1600, 3400, 'A', '見積書を送ります', '見積書を送ります');
            INSERT INTO recording_speakers VALUES ('{RECORDING_ID}', 'A', '話者甲', '話者甲', 0);
            INSERT INTO task_candidates (id, recording_id, segment_id, text, kind, commitment, owner_label,
                due_text, due_date, due_date_basis, review_state, review_note, reviewed_at_ms, created_at_ms)
                VALUES (11, '{RECORDING_ID}', 7, '見積書を送ります', 'commitment', 'explicit', 'A',
                        '12月2日', '2026-12-02', 'explicit_date', 'accepted', '確認済み', 5, 1),
                       (12, '{RECORDING_ID}', 7, '見積書を送ります', 'commitment', 'explicit', 'A',
                        '12月3日', '2026-12-03', 'explicit_date', 'pending', NULL, NULL, 2),
                       (13, '{RECORDING_ID}', 7, '見積書を送ります', 'commitment', 'explicit', 'A',
                        '12月3日', '2026-12-03', 'explicit_date', 'dismissed', '重複', 6, 3);
            """
        )
    finally:
        conn.close()


def test_version_2_tasks_survive_migration_open_and_can_be_completed(
    version_2_database: None, harness: Harness
) -> None:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION
        columns = {row[1] for row in conn.execute("PRAGMA table_info(task_candidates)")}
        assert {"completed_at_ms", "completion_note"} <= columns
    finally:
        conn.close()

    tasks = {t["task_id"]: t for t in harness.get("/v1/tasks").json()["tasks"]}
    assert set(tasks) == {11, 12, 13}
    assert all(t["completion"] == {"status": "open", "completed_at": None, "note": None} for t in tasks.values())
    assert tasks[11]["review"]["state"] == "accepted" and tasks[11]["review"]["note"] == "確認済み"
    assert tasks[13]["review"]["state"] == "dismissed"
    assert tasks[11]["source"]["ref"] == f"agentch:{RECORDING_ID}/segments/7@1600-3400ms"
    owner = tasks[11]["owner"]
    assert {k: owner[k] for k in ("label", "display_name", "status")} == {
        "label": "A", "display_name": "話者甲", "status": "labeled",
    }
    # Migrated speakers get an opaque id but are never assumed to be the recording owner.
    assert owner["speaker_id"].startswith("spk_") and owner["relation_to_owner"] == "unknown"
    assert tasks[11]["owner_relation"] == "unknown"

    follow_ups = harness.get("/v1/follow-ups").json()["follow_ups"]
    assert [i["task_id"] for i in follow_ups] == [11, 12]

    completed = harness.client.put("/v1/admin/tasks/11/completion", headers=harness.auth("admin"), json={})
    assert completed.status_code == 200, completed.text
    assert [i["task_id"] for i in harness.get("/v1/follow-ups").json()["follow_ups"]] == [12]
    assert harness.get("/v1/tasks", completion="completed").json()["tasks"][0]["source"] == tasks[11]["source"]
