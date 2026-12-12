"""FR-01.3 slice: admin correction of an EXISTING recording's clock (schema 8).

Covers the effective clock on REST and MCP read paths, immutable ingest/receipt provenance, the
append-only history with a mandatory expected revision, validation before any write, expiry that
only ever shortens (no deletion in the handler, no resurrection after purge), the follow-up hold
on due dates derived under an older clock revision with explicit revalidation, the worker race,
and the schema 7 -> 8 upgrade of a populated archive. All audio and timestamps are synthetic.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest
from conftest import Harness, drop_schema_12_objects, standard_wav, texts_script

import agentch.worker as worker_module
from agentch.db import SCHEMA_VERSION, connect, init_db
from agentch.due_recheck import recheck_legacy_due_dates
from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider

# Harness clock: 2026-12-01T03:00:00Z (12:00 Asia/Tokyo) = receipt; retention 10 days.
_START = "2026-11-30T10:00:00+09:00"  # 2026-11-30T01:00:00Z
_START_BEFORE_MIDNIGHT = "2026-11-30T23:59:57.500+09:00"  # first speech chunk spans local midnight
_REASON = "synthetic: device clock was reset before recording"


def _transcribed(harness: Harness, texts_for: list[str], *, seed: int, recorded_at: str | None = None) -> str:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    recording_id = harness.upload_ok(standard_wav(seed=seed), recorded_at=recorded_at)
    texts[recording_id] = texts_for
    harness.drain(worker)
    return recording_id


def _correct(harness: Harness, recording_id: str, **body: Any) -> Any:
    payload = {"reason": _REASON, **body}
    return harness.client.post(
        f"/v1/admin/recordings/{recording_id}/clock-corrections", headers=harness.auth("admin"), json=payload
    )


def _correct_ok(harness: Harness, recording_id: str, **body: Any) -> dict[str, Any]:
    response = _correct(harness, recording_id, **body)
    assert response.status_code == 200, response.text
    return response.json()


def _revalidate(harness: Harness, task_id: int, expected: int) -> Any:
    return harness.client.post(
        f"/v1/admin/tasks/{task_id}/due-revalidation", headers=harness.auth("admin"),
        json={"expected_clock_revision": expected},
    )


def _rows(harness: Harness, sql: str, *params: object) -> list[tuple]:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _tasks(harness: Harness, recording_id: str) -> dict[str, dict[str, Any]]:
    return {t["text"]: t for t in harness.get("/v1/tasks", recording_id=recording_id).json()["tasks"]}


def _follow_up_ids(harness: Harness) -> list[int]:
    return [f["task_id"] for f in harness.get("/v1/follow-ups").json()["follow_ups"]]


def test_correction_sets_effective_clock_on_rest_and_mcp_and_keeps_ingest_provenance(harness: Harness) -> None:
    recording_id = _transcribed(harness, ["明日までに送ります。", "予算の話"], seed=400)  # unknown time
    segments_before = harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]
    assert harness.get(f"/v1/recordings/{recording_id}").json()["audio_retention"]["expires_at"] == (
        "2026-12-11T03:00:00.000Z"  # receipt + 10 days
    )

    result = _correct_ok(harness, recording_id, start=_START, expected_revision=0)

    assert (result["changed"], result["revision"]) == (True, 1)
    (event,) = result["history"]
    assert (event["revision"], event["start"], event["reason"]) == (1, "2026-11-30T01:00:00.000Z", _REASON)
    assert event["previous_start"] is None and event["end"] is None

    view = harness.get(f"/v1/recordings/{recording_id}").json()
    assert view["occurred_at"] == "2026-11-30T01:00:00.000Z"
    assert view["time_basis"] == "admin_clock_correction"
    assert view["recording_time"]["trust"] == "admin_corrected"
    assert view["recording_time"]["source_end"] == "2026-11-30T01:00:09.000Z"
    assert view["recording_time"]["source_end_basis"] == "corrected_start_plus_measured_duration"
    assert view["recording_time"]["source_utc_offset"] == "+09:00"
    assert view["recording_time"]["received_at"] == "2026-12-01T03:00:00.000Z"
    clock = view["recording_clock"]
    assert (clock["revision"], clock["corrected"], clock["audio_expiry_shortened_by_revision"]) == (1, True, 1)
    assert clock["ingest"]["source_start"] is None and clock["ingest"]["basis"] == "not_provided"
    assert clock["ingest"]["trust"] == "unknown"
    assert view["audio_retention"]["expires_at"] == "2026-12-10T01:00:00.000Z"  # min(old, corrected + 10 d)
    assert view["audio_retention"]["basis"] == "server_received_at_fallback"  # intake basis is immutable
    assert _REASON not in json.dumps(view)  # private reason never reaches read scope
    expiries = _rows(harness, "SELECT expires_at_ms FROM audio_files WHERE recording_id = ?", recording_id)
    (recording_expiry,) = _rows(harness, "SELECT audio_expires_at_ms FROM recordings WHERE id = ?", recording_id)
    assert {e[0] for e in expiries} == {recording_expiry[0]}
    (ingest,) = _rows(
        harness, "SELECT occurred_at_ms, recorded_at_trusted, client_recorded_at, received_at_ms FROM recordings"
    )
    assert ingest[1:3] == (0, None) and ingest[0] == ingest[3]  # receipt fallback kept as ingested

    # Citations keep their original offsets; only the calendar placement changes.
    segments_after = harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]
    assert [s["citation"] for s in segments_after] == [s["citation"] for s in segments_before]
    assert segments_after[0]["spoken_at"] is not None and segments_before[0]["spoken_at"] is None
    assert {s["time_basis"] for s in segments_after} == {"admin_clock_correction"}

    found = harness.search("予算", from_date="2026-11-30", to_date="2026-11-30")["results"]
    assert [r["citation"]["recording_id"] for r in found] == [recording_id]
    assert harness.search("予算", from_date="2026-12-01", to_date="2026-12-01")["results"] == []
    listed = harness.get("/v1/recordings", from_date="2026-11-30", to_date="2026-11-30").json()["recordings"]
    assert [r["recording_id"] for r in listed] == [recording_id]

    server = McpServer(harness.client, harness.tokens["read"])
    response = server.handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "search_transcripts",
                   "arguments": {"query": "予算", "from_date": "2026-11-30", "to_date": "2026-11-30"}},
    })
    assert response is not None and response["result"]["isError"] is False
    mcp_results = json.loads(response["result"]["content"][0]["text"])["results"]
    assert [r["citation"] for r in mcp_results] == [r["citation"] for r in found]
    assert mcp_results[0]["spoken_at"] == found[0]["spoken_at"]

    admin_read = harness.get(f"/v1/admin/recordings/{recording_id}/clock", scope="admin").json()
    assert admin_read["revision"] == 1 and admin_read["history"][0]["reason"] == _REASON
    assert harness.get(f"/v1/admin/recordings/{recording_id}/clock", scope="read").status_code == 403


def test_unknown_time_task_is_held_then_resolved_only_by_explicit_revalidation(harness: Harness) -> None:
    recording_id = _transcribed(harness, ["明日までに送ります。"], seed=401)
    (task,) = _tasks(harness, recording_id).values()
    assert task["due"]["reference"] == "unknown_recording_time"

    _correct_ok(harness, recording_id, start=_START, expected_revision=0)

    (held,) = _tasks(harness, recording_id).values()
    assert held["due"] == task["due"]  # nothing rewritten by the correction
    assert held["due_revalidation"] == {
        "depends_on_recording_clock": True, "derived_at_clock_revision": 0,
        "current_clock_revision": 1, "needs_revalidation": True,
    }
    assert _follow_up_ids(harness) == []

    stale = _revalidate(harness, task["task_id"], expected=0)
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "clock_revision_conflict"
    assert _rows(harness, "SELECT COUNT(*) FROM task_due_revalidations") == [(0,)]

    done = _revalidate(harness, task["task_id"], expected=1)
    assert done.status_code == 200, done.text
    assert done.json()["changed"] is True
    assert done.json()["due"] == {
        "text": "明日", "date": "2026-12-01", "basis": "relative_to_recording_time", "reference": "chunk_local_date",
    }
    assert done.json()["due_revalidation"]["needs_revalidation"] is False
    assert _follow_up_ids(harness) == [task["task_id"]]
    (audit,) = _rows(harness, "SELECT previous_due_date_reference, due_date, clock_revision FROM task_due_revalidations")
    assert audit == ("unknown_recording_time", "2026-12-01", 1)
    assert _revalidate(harness, task["task_id"], expected=1).json()["changed"] is False


def test_absolute_and_unrelated_tasks_are_unaffected_and_review_does_not_release_the_hold(harness: Harness) -> None:
    corrected = _transcribed(harness, ["2026-12-03までに送ります。", "明日までに提出します。"], seed=402, recorded_at=_START)
    unrelated = _transcribed(harness, ["明日までに確認します。"], seed=403, recorded_at=_START)
    tasks = _tasks(harness, corrected)
    absolute, relative = tasks["2026-12-03までに送ります。"], tasks["明日までに提出します。"]
    (other,) = _tasks(harness, unrelated).values()
    assert relative["due"]["date"] == "2026-12-01"
    admin = harness.auth("admin")
    assert harness.client.patch(f"/v1/admin/tasks/{relative['task_id']}", headers=admin,
                                json={"review_state": "accepted"}).status_code == 200
    assert harness.client.put(f"/v1/admin/tasks/{relative['task_id']}/completion", headers=admin,
                              json={"note": "synthetic"}).status_code == 200

    _correct_ok(harness, corrected, start="2026-11-29T10:00:00+09:00", expected_revision=0)

    after = _tasks(harness, corrected)
    assert after["明日までに提出します。"]["due"] == relative["due"]  # accepted date not silently changed
    assert after["明日までに提出します。"]["completion"]["status"] == "completed"  # audit state kept
    assert after["2026-12-03までに送ります。"]["due_revalidation"]["needs_revalidation"] is False
    # Reopening and re-reviewing the old evidence does not make it notify-eligible.
    assert harness.client.delete(f"/v1/admin/tasks/{relative['task_id']}/completion", headers=admin).status_code == 200
    assert harness.client.patch(f"/v1/admin/tasks/{relative['task_id']}", headers=admin,
                                json={"review_state": "accepted"}).status_code == 200
    assert sorted(_follow_up_ids(harness)) == sorted([absolute["task_id"], other["task_id"]])
    assert _tasks(harness, unrelated)[other["text"]] == other

    done = _revalidate(harness, relative["task_id"], expected=1).json()
    assert done["due"]["date"] == "2026-11-30" and done["review"]["state"] == "accepted"
    assert relative["task_id"] in _follow_up_ids(harness)


def test_legacy_bulk_command_cannot_release_hold_after_a_clock_correction(harness: Harness) -> None:
    recording_id = _transcribed(harness, ["明日までに提出します。"], seed=412, recorded_at=_START)
    (task,) = _tasks(harness, recording_id).values()
    task_id = task["task_id"]
    conn = connect(harness.settings.db_path)
    try:
        conn.execute("UPDATE task_candidates SET due_date_reference = NULL WHERE id = ?", (task_id,))
        _correct_ok(harness, recording_id, start="2026-11-29T10:00:00+09:00", expected_revision=0)
        assert recheck_legacy_due_dates(conn, harness.settings.tz).examined == 0
        held = _tasks(harness, recording_id)[task["text"]]
        assert held["due"]["date"] == task["due"]["date"]
        assert held["due_revalidation"]["needs_revalidation"] is True
        assert task_id not in _follow_up_ids(harness)
        assert _revalidate(harness, task_id, expected=1).json()["due"]["date"] == "2026-11-30"
    finally:
        conn.close()


def test_correction_across_local_midnight_unresolves_and_back(harness: Harness) -> None:
    recording_id = _transcribed(harness, ["明日までに送ります。", "明日までに提出します。"], seed=404,
                                recorded_at=_START_BEFORE_MIDNIGHT)
    tasks = _tasks(harness, recording_id)
    spanning, after_midnight = tasks["明日までに送ります。"], tasks["明日までに提出します。"]
    assert spanning["due"]["reference"] == "chunk_spans_local_midnight"

    _correct_ok(harness, recording_id, start="2026-12-01T09:00:00+09:00", expected_revision=0)
    assert _follow_up_ids(harness) == []  # after_midnight was eligible, now held
    assert _revalidate(harness, spanning["task_id"], 1).json()["due"]["date"] == "2026-12-02"
    assert _revalidate(harness, after_midnight["task_id"], 1).json()["due"]["date"] == "2026-12-02"

    _correct_ok(harness, recording_id, start=_START_BEFORE_MIDNIGHT, expected_revision=1)
    redone = _revalidate(harness, spanning["task_id"], 2).json()
    assert redone["due"] == {"text": "明日", "date": None, "basis": None, "reference": "chunk_spans_local_midnight"}
    assert spanning["task_id"] not in _follow_up_ids(harness)


_INVALID = [
    ({"start": "not a time", "expected_revision": 0}, 422, "invalid_start"),
    ({"start": "2026-11-30T10:00:00", "expected_revision": 0}, 422, "invalid_start"),  # no UTC offset
    ({"start": "2010-01-01T00:00:00+00:00", "expected_revision": 0}, 422, "start_implausibly_old"),
    ({"start": "2026-12-01T12:10:00+09:00", "expected_revision": 0}, 422, "start_after_receipt"),
    ({"start": _START, "end": "2026-11-30T09:00:00+09:00", "expected_revision": 0}, 422, "end_not_after_start"),
    ({"start": "2026-11-28T10:00:00+09:00", "end": "2026-11-30T10:00:01+09:00", "expected_revision": 0},
     422, "span_too_long"),
    ({"start": _START, "end": "2026-12-01T12:10:00+09:00", "expected_revision": 0}, 422, "end_after_receipt"),
    ({"start": _START, "expected_revision": 0, "reason": "   "}, 422, "invalid_reason"),
    ({"start": _START, "expected_revision": 0, "reason": "x" * 501}, 422, None),
    ({"start": _START, "reason": _REASON}, 422, None),  # expected_revision is mandatory
    ({"start": _START, "expected_revision": 1}, 409, "clock_revision_conflict"),  # stale approval
]


@pytest.mark.parametrize(("body", "status", "code"), _INVALID)
def test_invalid_or_stale_requests_change_nothing(
    harness: Harness, body: dict[str, Any], status: int, code: str | None
) -> None:
    recording_id = _transcribed(harness, ["予算の話"], seed=405, recorded_at=_START)
    before = _rows(harness, "SELECT * FROM recordings"), _rows(harness, "SELECT * FROM audio_files")

    response = harness.client.post(
        f"/v1/admin/recordings/{recording_id}/clock-corrections", headers=harness.auth("admin"),
        json={"reason": _REASON, **body},
    )

    assert response.status_code == status, response.text
    if code is not None:
        assert response.json()["detail"]["code"] == code
    assert (_rows(harness, "SELECT * FROM recordings"), _rows(harness, "SELECT * FROM audio_files")) == before
    assert _rows(harness, "SELECT COUNT(*) FROM recording_clock_revisions") == [(0,)]


def test_unchanged_requests_append_nothing_and_revisions_are_monotonic(harness: Harness) -> None:
    recording_id = _transcribed(harness, ["予算の話"], seed=406, recorded_at=_START)

    same_as_ingest = _correct_ok(harness, recording_id, start="2026-11-30T01:00:00Z", expected_revision=0)
    assert (same_as_ingest["changed"], same_as_ingest["revision"], same_as_ingest["history"]) == (False, 0, [])

    _correct_ok(harness, recording_id, start=_START, end="2026-11-30T11:00:00+09:00", expected_revision=0)
    repeat = _correct_ok(harness, recording_id, start=_START, end="2026-11-30T11:00:00+09:00", expected_revision=1)
    assert (repeat["changed"], len(repeat["history"])) == (False, 1)
    assert repeat["recording_time"]["source_end_basis"] == "admin_clock_correction"
    assert _correct(harness, recording_id, start=_START, expected_revision=0).status_code == 409
    _correct_ok(harness, recording_id, start=_START, expected_revision=1)  # drops the explicit end
    assert [h["revision"] for h in harness.get(
        f"/v1/admin/recordings/{recording_id}/clock", scope="admin").json()["history"]] == [1, 2]

    conn = sqlite3.connect(harness.settings.db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE recordings SET occurred_at_ms = 0")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE recording_clock_revisions SET reason = 'x'")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE recordings SET clock_revision = 0")
    finally:
        conn.close()


def test_expiry_only_shortens_never_deletes_in_handler_and_never_resurrects(harness: Harness) -> None:
    provider = FakeTranscriptionProvider()
    worker = harness.make_worker(provider)
    live = harness.upload_ok(standard_wav(seed=407), recorded_at=_START)  # still queued

    # Later corrected anchor: the stored deadline is kept, never extended.
    later = _correct_ok(harness, live, start="2026-12-01T11:00:00+09:00", expected_revision=0)
    assert later["audio_retention"]["expires_at"] == "2026-12-10T01:00:00.000Z"
    assert later["recording_clock"]["audio_expiry_shortened_by_revision"] is None

    shortened = _correct_ok(harness, live, start="2026-11-15T10:00:00+09:00", expected_revision=1)
    assert shortened["audio_retention"]["expires_at"] == "2026-11-25T01:00:00.000Z"  # already past
    assert shortened["audio_retention"]["purged"] is False
    assert _rows(harness, "SELECT COUNT(*) FROM audio_files WHERE deleted_at_ms IS NULL AND recording_id = ?", live) == [(1,)]

    harness.drain(worker)  # the existing timed checks act on the effective expiry
    assert provider.calls == []
    assert harness.job_for(live)["status"] == "failed"
    harness.client.post("/v1/admin/retention/purge", headers=harness.auth("admin"))
    assert harness.get(f"/v1/recordings/{live}").json()["audio_retention"]["purged"] is True

    # A purged recording can still get its text metadata corrected; nothing comes back.
    after_purge = _correct_ok(harness, live, start="2026-11-16T10:00:00+09:00", expected_revision=2)
    assert after_purge["changed"] is True
    assert after_purge["audio_retention"]["expires_at"] == "2026-11-25T01:00:00.000Z"
    assert after_purge["audio_retention"]["purged"] is True
    assert harness.job_for(live)["status"] == "failed"
    assert _rows(harness, "SELECT COUNT(*) FROM audio_files WHERE deleted_at_ms IS NULL AND recording_id = ?", live) == [(0,)]


def test_correction_racing_task_extraction_leaves_the_new_tasks_held(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    recording_id = harness.upload_ok(standard_wav(seed=408), recorded_at=_START)
    texts[recording_id] = ["明日までに送ります。"]
    original = worker_module.extract_task_candidates

    def extract_then_correct(*args: Any, **kwargs: Any) -> Any:
        drafts = original(*args, **kwargs)  # derived under clock revision 0
        _correct_ok(harness, recording_id, start="2026-11-29T10:00:00+09:00", expected_revision=0)
        return drafts

    monkeypatch.setattr(worker_module, "extract_task_candidates", extract_then_correct)
    harness.drain(worker)

    (task,) = _tasks(harness, recording_id).values()
    assert task["due"]["date"] == "2026-12-01"  # derived from the old clock ...
    assert task["due_revalidation"]["needs_revalidation"] is True  # ... and therefore held
    assert _follow_up_ids(harness) == []
    assert _revalidate(harness, task["task_id"], 1).json()["due"]["date"] == "2026-11-30"


# --- schema 7 -> 8 upgrade of a populated archive -----------------------------------------

# Verbatim recordings / task_candidates columns from schema 7; temporary names allow copying rows.
_V7_RECORDINGS_DDL = """
CREATE TABLE recordings_v7 (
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
    transcribed_at_ms INTEGER,
    client_recorded_end_at TEXT,
    recorded_end_basis TEXT,
    source_end_at_ms INTEGER,
    retention_basis TEXT
);
"""
_V7_TASKS_DDL = """
CREATE TABLE task_candidates_v7 (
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
    completed_at_ms INTEGER,
    completion_note TEXT,
    due_date_reference TEXT,
    review_evidence_version INTEGER
);
"""
_SCHEMA_8_COLUMNS = ("clock_revision", "clock_start_at_ms", "clock_start_input", "clock_end_at_ms",
                     "audio_expiry_clock_revision", "due_clock_revision")
_AUDITED_TABLES = ("recordings", "audio_files", "chunks", "jobs", "segments", "task_candidates",
                   "recording_speakers", "segment_revisions", "usage_events")


def _snapshot(conn: sqlite3.Connection) -> dict[str, list[tuple]]:
    snapshot = {}
    for table in _AUDITED_TABLES:
        columns = [r[1] for r in conn.execute(f"PRAGMA table_info({table})") if r[1] not in _SCHEMA_8_COLUMNS]
        snapshot[table] = conn.execute(f"SELECT {', '.join(columns)} FROM {table} ORDER BY rowid").fetchall()
    return snapshot


def _rewind(conn: sqlite3.Connection, table: str, ddl: str) -> None:
    conn.execute(ddl)
    columns = ", ".join(r[1] for r in conn.execute(f"PRAGMA table_info({table}_v7)"))
    conn.execute(f"INSERT INTO {table}_v7 ({columns}) SELECT {columns} FROM {table}")
    conn.execute(f"DROP TABLE {table}")
    conn.execute(f"ALTER TABLE {table}_v7 RENAME TO {table}")


def _drop_schema_11_objects(conn: sqlite3.Connection) -> None:
    names = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'streaming\\_analysis\\_checkpoints\\_%' ESCAPE '\\'"
    )]
    assert len(names) == 6  # guard + five cleanup triggers; fails loudly if schema 11 changes
    for name in names:
        conn.execute(f"DROP TRIGGER {name}")
    assert conn.execute("SELECT COUNT(*) FROM streaming_analysis_checkpoints").fetchone()[0] == 0
    conn.execute("DROP TABLE streaming_analysis_checkpoints")


def test_populated_version_7_archive_upgrades_unchanged_and_reopens(harness: Harness) -> None:
    trusted = _transcribed(harness, ["明日までに送ります。", "2026-12-03までに提出します。"], seed=409, recorded_at=_START)
    unknown = _transcribed(harness, ["明日までに確認します。"], seed=410)
    views_before = {r: harness.get(f"/v1/recordings/{r}").json() for r in (trusted, unknown)}
    tasks_before = harness.get("/v1/tasks").json()
    follow_ups_before = harness.get("/v1/follow-ups").json()
    assert follow_ups_before["follow_ups"]

    conn = sqlite3.connect(harness.settings.db_path)
    try:
        # This fixture reconstructs an archive from before schema 9. Those archives
        # did not have these cross-table triggers on the task table being rebuilt.
        drop_schema_12_objects(conn)  # nor the schema 12 cancellation log (its triggers cite task_candidates)
        conn.execute("DROP TRIGGER IF EXISTS task_due_revalidations_mutation_insert")
        conn.execute("DROP TRIGGER IF EXISTS task_due_revalidations_mutation_delete")
        # Nor the schema 11 checkpoint table and its triggers (whose bodies reference recordings).
        _drop_schema_11_objects(conn)
        _rewind(conn, "recordings", _V7_RECORDINGS_DDL)
        _rewind(conn, "task_candidates", _V7_TASKS_DDL)
        for name in ("recording_clock_revisions", "task_due_revalidations"):
            conn.execute(f"DROP TABLE {name}")
        conn.execute("UPDATE schema_meta SET version = 7")
        conn.commit()
        before = _snapshot(conn)
    finally:
        conn.close()

    init_db(harness.settings.db_path)  # what the next start of the API or worker does

    conn = sqlite3.connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 13
        assert _snapshot(conn) == before
        assert conn.execute(
            "SELECT clock_revision, clock_start_at_ms, clock_end_at_ms, audio_expiry_clock_revision FROM recordings"
        ).fetchall() == [(0, None, None, None)] * 2
        assert {r[0] for r in conn.execute("SELECT due_clock_revision FROM task_candidates")} == {0}
        assert conn.execute("SELECT COUNT(*) FROM recording_clock_revisions").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM streaming_analysis_checkpoints").fetchone()[0] == 0
    finally:
        conn.close()
    for recording_id, view in views_before.items():
        assert harness.get(f"/v1/recordings/{recording_id}").json() == view
    assert harness.get("/v1/tasks").json() == tasks_before
    assert harness.get("/v1/follow-ups").json() == follow_ups_before

    _correct_ok(harness, trusted, start="2026-11-29T10:00:00+09:00", expected_revision=0)
    init_db(harness.settings.db_path)  # reopen: idempotent, history and triggers kept
    clock = harness.get(f"/v1/admin/recordings/{trusted}/clock", scope="admin").json()
    assert (clock["revision"], len(clock["history"])) == (1, 1)
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE recordings SET received_at_ms = 0")
    finally:
        conn.close()
    held = {t["text"]: t for t in harness.get("/v1/tasks", recording_id=trusted).json()["tasks"]}
    assert held["明日までに送ります。"]["due_revalidation"]["needs_revalidation"] is True
    assert held["2026-12-03までに提出します。"]["due_revalidation"]["needs_revalidation"] is False
