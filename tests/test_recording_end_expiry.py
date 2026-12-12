"""FR-01.3 / FR-07.4 slice: explicit trusted source end on fresh manual uploads, end-based audio
expiry capped at receipt + retention days, explicit fallbacks, and the schema 6 -> 7 upgrade of a
populated archive. All audio and timestamps are synthetic (generated WAV fixtures only).
"""

from __future__ import annotations

import sqlite3
from typing import Any

import pytest
from conftest import Harness, drop_schema_12_objects, standard_wav, texts_script

from agentch.db import SCHEMA_VERSION, init_db
from agentch.providers import FakeTranscriptionProvider

# The harness clock is 2026-12-01T03:00:00Z (receipt); retention is 10 days.
_START = "2026-11-30T10:00:00+09:00"  # 2026-11-30T01:00:00Z


def _upload(harness: Harness, seed: int, **form: str) -> Any:
    data = {"model": "whisper-1", **form}
    return harness.client.post(
        "/v1/audio/transcriptions", headers=harness.auth("ingest"), data=data,
        files={"file": ("conversation.wav", standard_wav(seed=seed), "audio/wav")},
    )


def _upload_ok(harness: Harness, seed: int, **form: str) -> str:
    response = _upload(harness, seed, **form)
    assert response.status_code == 202, response.text
    return response.json()["agentch"]["recording_id"]


def _db_rows(harness: Harness, sql: str, *params: object) -> list[sqlite3.Row]:
    conn = sqlite3.connect(harness.settings.db_path)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def test_trusted_manual_end_anchors_expiry_and_is_reported_as_source_end(harness: Harness) -> None:
    recording_id = _upload_ok(
        harness, 300, source="manual", recorded_at=_START, recorded_end_at="2026-11-30T22:00:00+09:00"
    )

    view = harness.get(f"/v1/recordings/{recording_id}").json()

    assert view["recording_time"]["source_start"] == "2026-11-30T01:00:00.000Z"
    assert view["recording_time"]["source_end"] == "2026-11-30T13:00:00.000Z"
    assert view["recording_time"]["source_end_basis"] == "client_recorded_end_at"
    assert view["recording_time"]["end_input_basis"] == "client_recorded_end_at"
    assert view["recording_time"]["received_at"] == "2026-12-01T03:00:00.000Z"
    assert view["audio_retention"] == {
        "expires_at": "2026-12-10T13:00:00.000Z", "basis": "source_end", "purged_at": None, "purged": False,
    }
    (row,) = _db_rows(harness, "SELECT expires_at_ms FROM audio_files WHERE recording_id = ?", recording_id)
    (rec,) = _db_rows(harness, "SELECT audio_expires_at_ms FROM recordings WHERE id = ?", recording_id)
    assert row["expires_at_ms"] == rec["audio_expires_at_ms"]


def test_end_within_clock_skew_after_receipt_is_trusted_but_expiry_is_capped_at_receipt(harness: Harness) -> None:
    recording_id = _upload_ok(
        harness, 301, source="manual", recorded_at=_START, recorded_end_at="2026-12-01T12:02:00+09:00"
    )

    view = harness.get(f"/v1/recordings/{recording_id}").json()

    assert view["recording_time"]["source_end"] == "2026-12-01T03:02:00.000Z"
    assert view["audio_retention"]["expires_at"] == "2026-12-11T03:00:00.000Z"  # receipt + 10 days
    assert view["audio_retention"]["basis"] == "source_end_capped_at_receipt"


@pytest.mark.parametrize(
    ("form", "end_input_basis", "retention_basis", "expires_at"),
    [
        ({"source": "auday", "recorded_at": _START, "recorded_end_at": "2026-11-30T22:00:00+09:00"},
         "not_supported_for_source", "source_start", "2026-12-10T01:00:00.000Z"),
        ({"source": "manual", "recorded_at": _START, "recorded_end_at": "2026-11-30T22:00:00"},
         "unparseable_or_missing_utc_offset", "source_start", "2026-12-10T01:00:00.000Z"),
        ({"source": "manual", "recorded_end_at": "2026-11-30T22:00:00+09:00"},
         "start_not_trusted", "server_received_at_fallback", "2026-12-11T03:00:00.000Z"),
        ({"source": "manual", "recorded_at": "2026-11-30T22:00:00+09:00", "recorded_end_at": _START},
         "not_after_start", "source_start", "2026-12-10T13:00:00.000Z"),
        ({"source": "manual", "recorded_at": _START, "recorded_end_at": "2026-12-01T12:30:00+09:00"},
         "in_future", "source_start", "2026-12-10T01:00:00.000Z"),
        ({"source": "manual", "recorded_at": "2026-11-28T10:00:00+09:00", "recorded_end_at": "2026-11-30T10:00:01+09:00"},
         "span_too_long", "source_start", "2026-12-08T01:00:00.000Z"),
    ],
)
def test_untrusted_end_keeps_the_explicit_safe_fallback_and_raw_provenance(
    harness: Harness, form: dict[str, str], end_input_basis: str, retention_basis: str, expires_at: str
) -> None:
    recording_id = _upload_ok(harness, 302, **form)

    view = harness.get(f"/v1/recordings/{recording_id}").json()

    assert view["recording_time"]["end_input_basis"] == end_input_basis
    assert view["recording_time"]["source_end_basis"] is None
    assert view["recording_time"]["source_end"] is None
    assert view["audio_retention"]["basis"] == retention_basis
    assert view["audio_retention"]["expires_at"] == expires_at
    (row,) = _db_rows(
        harness, "SELECT client_recorded_end_at, source_end_at_ms FROM recordings WHERE id = ?", recording_id
    )
    assert (row["client_recorded_end_at"], row["source_end_at_ms"]) == (form["recorded_end_at"], None)


def test_no_end_keeps_start_based_expiry(harness: Harness) -> None:
    recording_id = _upload_ok(harness, 303, source="manual", recorded_at=_START)

    view = harness.get(f"/v1/recordings/{recording_id}").json()

    assert view["recording_time"]["end_input_basis"] is None
    assert (view["audio_retention"]["basis"], view["audio_retention"]["expires_at"]) == (
        "source_start", "2026-12-10T01:00:00.000Z"
    )


def test_duplicate_upload_with_an_end_never_changes_the_existing_recording(harness: Harness) -> None:
    recording_id = _upload_ok(harness, 304, source="manual", recorded_at=_START)
    before = [tuple(r) for r in _db_rows(harness, "SELECT * FROM recordings")]
    files_before = [tuple(r) for r in _db_rows(harness, "SELECT * FROM audio_files")]

    again = _upload(harness, 304, source="manual", recorded_at=_START, recorded_end_at="2026-11-30T22:00:00+09:00")

    assert again.status_code == 202 and again.json()["agentch"]["duplicate"] is True
    assert again.json()["agentch"]["recording_id"] == recording_id
    assert [tuple(r) for r in _db_rows(harness, "SELECT * FROM recordings")] == before
    assert [tuple(r) for r in _db_rows(harness, "SELECT * FROM audio_files")] == files_before


# --- schema 6 -> 7 upgrade of a populated archive -----------------------------------------

# Verbatim recordings table from schema 6; the temporary name allows copying rows.
_V6_RECORDINGS_DDL = """
CREATE TABLE recordings_v6 (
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
"""
_SCHEMA_7_COLUMNS = ("client_recorded_end_at", "recorded_end_basis", "source_end_at_ms", "retention_basis")
_NEW_RECORDING_COLUMNS = _SCHEMA_7_COLUMNS + (
    "clock_revision", "clock_start_at_ms", "clock_end_at_ms", "clock_start_input", "audio_expiry_clock_revision",
)
_AUDITED_TABLES = ("recordings", "audio_files", "chunks", "jobs", "segments", "task_candidates",
                   "recording_speakers", "segment_revisions", "usage_events")


def _snapshot(conn: sqlite3.Connection) -> dict[str, list[tuple]]:
    snapshot = {}
    for table in _AUDITED_TABLES:
        columns = [r[1] for r in conn.execute(f"PRAGMA table_info({table})") if table != "recordings" or r[1] not in _NEW_RECORDING_COLUMNS]
        snapshot[table] = conn.execute(f"SELECT {', '.join(columns)} FROM {table} ORDER BY rowid").fetchall()
    return snapshot


def _drop_schema_11_objects(conn: sqlite3.Connection) -> None:
    names = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'streaming\\_analysis\\_checkpoints\\_%' ESCAPE '\\'"
    )]
    assert len(names) == 6  # guard + five cleanup triggers; fails loudly if schema 11 changes
    for name in names:
        conn.execute(f"DROP TRIGGER {name}")
    assert conn.execute("SELECT COUNT(*) FROM streaming_analysis_checkpoints").fetchone()[0] == 0
    conn.execute("DROP TABLE streaming_analysis_checkpoints")


def test_populated_version_6_archive_upgrades_without_changing_any_row(harness: Harness) -> None:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    trusted = harness.upload_ok(standard_wav(seed=305), recorded_at=_START)
    unknown = harness.upload_ok(standard_wav(seed=306))
    texts[trusted] = ["明日までに送ります。", "確認しました"]
    texts[unknown] = ["予算の話"]
    harness.drain(worker)
    views_before = {r: harness.get(f"/v1/recordings/{r}").json() for r in (trusted, unknown)}
    tasks_before = harness.get("/v1/tasks").json()
    follow_ups_before = harness.get("/v1/follow-ups").json()

    conn = sqlite3.connect(harness.settings.db_path)
    try:
        # A version 6 archive predates schema 11: remove its checkpoint table and the triggers
        # whose bodies reference recordings before the table is rebuilt (init_db recreates them).
        drop_schema_12_objects(conn)
        _drop_schema_11_objects(conn)
        conn.execute(_V6_RECORDINGS_DDL)
        columns = ", ".join(r[1] for r in conn.execute("PRAGMA table_info(recordings_v6)"))
        conn.execute(f"INSERT INTO recordings_v6 ({columns}) SELECT {columns} FROM recordings")
        conn.execute("DROP TABLE recordings")
        conn.execute("ALTER TABLE recordings_v6 RENAME TO recordings")
        conn.execute("UPDATE schema_meta SET version = 6")
        conn.commit()
        before = _snapshot(conn)
    finally:
        conn.close()

    init_db(harness.settings.db_path)  # what the next start of the API or worker does

    conn = sqlite3.connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 15
        assert _snapshot(conn) == before
        new_values = conn.execute(f"SELECT {', '.join(_SCHEMA_7_COLUMNS)} FROM recordings").fetchall()
        assert new_values == [(None, None, None, None)] * 2
        # Chained v7 -> v8: no clock correction in force, revision 0, expiry untouched by v8.
        v8_values = conn.execute(
            "SELECT clock_revision, clock_start_at_ms, clock_end_at_ms, clock_start_input,"
            " audio_expiry_clock_revision FROM recordings"
        ).fetchall()
        assert v8_values == [(0, None, None, None, None)] * 2
        assert conn.execute("SELECT COUNT(*) FROM recording_clock_revisions").fetchone()[0] == 0
        assert {r[0] for r in conn.execute("SELECT due_clock_revision FROM task_candidates")} <= {0}
        assert conn.execute("SELECT COUNT(*) FROM streaming_analysis_checkpoints").fetchone()[0] == 0
    finally:
        conn.close()
    for recording_id, view in views_before.items():
        after = harness.get(f"/v1/recordings/{recording_id}").json()
        assert after == view  # legacy retention basis and derived end are reported exactly as before
    assert views_before[trusted]["audio_retention"]["basis"] == "source_start"
    assert views_before[unknown]["audio_retention"]["basis"] == "server_received_at_fallback"
    assert harness.get("/v1/tasks").json() == tasks_before
    assert harness.get("/v1/follow-ups").json() == follow_ups_before


def test_cli_ingest_sends_recorded_end_at_as_a_manual_form_field(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from agentch import cli

    audio = tmp_path / "synthetic.wav"
    audio.write_bytes(standard_wav(seed=307))
    sent: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        sent.update(url=url, data=kwargs["data"])
        return httpx.Response(202, text="{}", request=httpx.Request("POST", url))

    monkeypatch.setenv("AGENTCH_INGEST_TOKEN", "synthetic-token")
    monkeypatch.setenv("AGENTCH_API_URL", "http://agentch.invalid")
    monkeypatch.setattr(cli.httpx, "post", fake_post)

    code = cli.main(["ingest", str(audio), "--recorded-at", _START, "--recorded-end-at", "2026-11-30T22:00:00+09:00"])

    assert code == 0
    assert sent["url"] == "http://agentch.invalid/v1/audio/transcriptions"
    assert sent["data"] == {
        "source": "manual", "model": "agentch-manual-intake",
        "recorded_at": _START, "recorded_end_at": "2026-11-30T22:00:00+09:00",
    }
