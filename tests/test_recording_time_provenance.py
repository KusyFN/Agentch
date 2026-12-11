"""Recording-time provenance: source start/end, receipt, chunk-precision speech time, date filters,
retention basis, chunk-safe relative due dates, and the schema 3 -> 4 upgrade of a populated archive.

All audio and timestamps are synthetic.
"""

from __future__ import annotations

import json
import sqlite3
from zoneinfo import ZoneInfo

import pytest
from conftest import Harness, drop_schema_12_objects, standard_wav, texts_script

from agentch.db import SCHEMA_VERSION, init_db
from agentch.due_recheck import recheck_legacy_due_dates
from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider

# Midnight Asia/Tokyo falls 2.5 s into the recording, inside the first speech chunk (about 2-3 s);
# the second chunk (about 6-7 s) is entirely on 2026-12-01.
_START_BEFORE_MIDNIGHT = "2026-11-30T23:59:57.500+09:00"


# Verbatim task table columns and constraints from schema 3 (44902a6);
# the temporary name allows copying test rows without relying on DROP COLUMN.
_V3_TASK_DDL = """
CREATE TABLE task_candidates_v3 (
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
    completion_note TEXT
);
"""


# Speaker slots have their v3 layout before applying versioned upgrades.
_V3_SPEAKER_DDL = """
CREATE TABLE recording_speakers_v3 (
    recording_id TEXT NOT NULL REFERENCES recordings(id),
    label TEXT NOT NULL CHECK (label GLOB '[A-Z]'),
    -- Set only by an admin. NULL means unnamed; names are never inferred.
    display_name TEXT,
    display_name_norm TEXT,
    name_updated_at_ms INTEGER,
    PRIMARY KEY (recording_id, label)
);
"""

def _transcribed(harness: Harness, texts_for: list[str], *, seed: int, recorded_at: str | None = None) -> str:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    recording_id = harness.upload_ok(standard_wav(seed=seed), recorded_at=recorded_at)
    texts[recording_id] = texts_for
    harness.drain(worker)
    return recording_id


def test_trusted_recording_exposes_source_start_end_offset_receipt_and_retention_basis(harness: Harness) -> None:
    recording_id = _transcribed(harness, ["議事録を残します", "予算の話"], recorded_at="2026-11-30T10:00:00+09:00", seed=70)

    recording = harness.get(f"/v1/recordings/{recording_id}").json()

    assert recording["occurred_at"] == "2026-11-30T01:00:00.000Z"
    assert recording["time_basis"] == "device_recorded_at"
    assert recording["recording_time"] == {
        "source_start": "2026-11-30T01:00:00.000Z",
        "source_end": "2026-11-30T01:00:09.000Z",  # start + 9 s measured from the decoded audio
        "source_end_basis": "source_start_plus_measured_duration",
        "end_input_basis": None,
        "source_utc_offset": "+09:00",
        "trust": "trusted",
        "basis": "client_recorded_at",
        "received_at": "2026-12-01T03:00:00.000Z",
        "measured_duration_ms": 9000,
    }
    # The deadline is still anchored on the source start, as before this change.
    assert recording["audio_retention"]["expires_at"] == "2026-12-10T01:00:00.000Z"
    assert recording["audio_retention"]["basis"] == "source_start"


def test_source_end_is_null_until_duration_is_measured(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=71), recorded_at="2026-11-30T10:00:00+09:00")

    time = harness.get(f"/v1/recordings/{recording_id}").json()["recording_time"]

    assert time["source_start"] == "2026-11-30T01:00:00.000Z"
    assert (time["source_end"], time["source_end_basis"], time["measured_duration_ms"]) == (None, None, None)


def test_speech_time_has_chunk_precision_and_citations_keep_their_offsets(harness: Harness) -> None:
    recording_id = _transcribed(
        harness, ["見積書を送ります", "確認しました"], recorded_at="2026-11-30T10:00:00+09:00", seed=79
    )

    segments = harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]

    for segment in segments:
        assert segment["time_precision"] == "chunk"
        assert segment["spoken_at"] == segment["spoken_within"]["start"]
        assert segment["spoken_within"]["start"] < segment["spoken_within"]["end"]
        citation = segment["citation"]
        assert citation["ref"] == (
            f"agentch:{recording_id}/segments/{citation['segment_id']}@{citation['start_ms']}-{citation['end_ms']}ms"
        )


def test_unknown_time_is_never_reported_as_speech_time_or_returned_by_date_filters(harness: Harness) -> None:
    known = _transcribed(harness, ["共通の話題です"], recorded_at="2026-12-01T09:00:00+09:00", seed=72)
    unknown = _transcribed(harness, ["共通の話題です"], seed=73)  # received 2026-12-01 12:00 JST

    unfiltered = harness.search("共通")["results"]
    assert {r["citation"]["recording_id"] for r in unfiltered} == {known, unknown}
    unknown_hit = next(r for r in unfiltered if r["citation"]["recording_id"] == unknown)
    assert unknown_hit["spoken_at"] is None
    assert unknown_hit["spoken_within"] == {"start": None, "end": None}
    assert unknown_hit["time_basis"] == "unknown"

    # The receive date (2026-12-01) must not make the unknown-time recording match.
    filtered = harness.search("共通", from_date="2026-12-01", to_date="2026-12-01")["results"]
    assert [r["citation"]["recording_id"] for r in filtered] == [known]
    listed = harness.get("/v1/recordings", from_date="2026-12-01", to_date="2026-12-01").json()["recordings"]
    assert [r["recording_id"] for r in listed] == [known]
    all_listed = harness.get("/v1/recordings").json()["recordings"]
    assert {r["recording_id"] for r in all_listed} == {known, unknown}


def test_relative_due_date_from_a_chunk_spanning_local_midnight_is_not_resolved(harness: Harness) -> None:
    recording_id = _transcribed(
        harness, ["明日までに送ります。", "明日までに提出します。"], recorded_at=_START_BEFORE_MIDNIGHT, seed=74
    )

    tasks = {t["text"]: t for t in harness.get("/v1/tasks", recording_id=recording_id).json()["tasks"]}

    spanning = tasks["明日までに送ります。"]
    assert spanning["source"]["spoken_within"]["start"] < "2026-11-30T15:00:00.000Z" < spanning["source"]["spoken_within"]["end"]
    assert spanning["due"] == {"text": "明日", "date": None, "basis": None, "reference": "chunk_spans_local_midnight"}
    after_midnight = tasks["明日までに提出します。"]
    assert after_midnight["due"] == {
        "text": "明日", "date": "2026-12-02", "basis": "relative_to_recording_time", "reference": "chunk_local_date",
    }
    follow_ups = harness.get("/v1/follow-ups").json()["follow_ups"]
    assert [f["task_id"] for f in follow_ups] == [after_midnight["task_id"]]


def test_unknown_time_relative_due_date_stays_unresolved(harness: Harness) -> None:
    recording_id = _transcribed(harness, ["明日までに送ります。"], seed=75)

    (task,) = harness.get("/v1/tasks", recording_id=recording_id).json()["tasks"]

    assert task["due"] == {"text": "明日", "date": None, "basis": None, "reference": "unknown_recording_time"}
    assert task["source"]["spoken_at"] is None
    assert harness.get("/v1/follow-ups").json()["follow_ups"] == []


def test_mcp_tools_return_the_same_provenance_and_filter_unknown_time(harness: Harness) -> None:
    known = _transcribed(harness, ["出張の相談"], recorded_at="2026-12-01T09:00:00+09:00", seed=76)
    _transcribed(harness, ["出張の相談"], seed=77)
    server = McpServer(harness.client, harness.tokens["read"])

    def call(name: str, arguments: dict) -> dict:
        response = server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        )
        assert response is not None and response["result"]["isError"] is False
        return json.loads(response["result"]["content"][0]["text"])

    found = call("search_transcripts", {"query": "出張", "from_date": "2026-12-01", "to_date": "2026-12-01"})
    assert [r["citation"]["recording_id"] for r in found["results"]] == [known]
    assert found["results"][0]["time_precision"] == "chunk"
    recordings = call("list_recordings", {})["recordings"]
    unknown_view = next(r for r in recordings if r["recording_id"] != known)
    assert unknown_view["occurred_at"] is None
    assert unknown_view["recording_time"]["source_start"] is None
    assert unknown_view["recording_time"]["received_at"] == "2026-12-01T03:00:00.000Z"


# --- schema 3 -> 4 upgrade of a populated archive -----------------------------------------


@pytest.fixture
def version_3_archive(harness: Harness) -> dict[str, object]:
    """A real archive, rewound to schema 3 with legacy recording-start-anchored due dates."""
    recording_id = _transcribed(
        harness, ["明日までに送ります。", "明日までに提出します。"], recorded_at=_START_BEFORE_MIDNIGHT, seed=78
    )
    tasks = {t["text"]: t for t in harness.get("/v1/tasks", recording_id=recording_id).json()["tasks"]}
    spanning_id = tasks["明日までに送ります。"]["task_id"]
    after_id = tasks["明日までに提出します。"]["task_id"]
    accepted = harness.client.patch(
        f"/v1/admin/tasks/{spanning_id}", headers=harness.auth("admin"),
        json={"review_state": "accepted", "note": "確認済み"},
    )
    assert accepted.status_code == 200, accepted.text

    segments_before = harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        # Before schema 4 both "明日" were resolved from the recording start date (2026-11-30).
        conn.execute(
            """UPDATE task_candidates SET due_date = '2026-12-01', due_date_basis = 'relative_to_recording_time'
               WHERE recording_id = ?""",
            (recording_id,),
        )
        # This fixture reconstructs an archive from before schema 9. Those archives
        # did not have these cross-table triggers on the task table being rebuilt.
        drop_schema_12_objects(conn)  # nor the schema 12 cancellation log and its task triggers
        conn.execute("DROP TRIGGER IF EXISTS task_due_revalidations_mutation_insert")
        conn.execute("DROP TRIGGER IF EXISTS task_due_revalidations_mutation_delete")
        conn.execute(_V3_TASK_DDL)
        columns = ", ".join(row[1] for row in conn.execute("PRAGMA table_info(task_candidates_v3)"))
        conn.execute(f"INSERT INTO task_candidates_v3 ({columns}) SELECT {columns} FROM task_candidates")
        conn.execute("DROP TABLE task_candidates")
        conn.execute("ALTER TABLE task_candidates_v3 RENAME TO task_candidates")
        conn.execute(_V3_SPEAKER_DDL)
        speaker_columns = ", ".join(row[1] for row in conn.execute("PRAGMA table_info(recording_speakers_v3)"))
        conn.execute(
            f"INSERT INTO recording_speakers_v3 ({speaker_columns}) SELECT {speaker_columns} FROM recording_speakers"
        )
        conn.execute("DROP TABLE recording_speakers")
        conn.execute("ALTER TABLE recording_speakers_v3 RENAME TO recording_speakers")
        conn.execute("UPDATE schema_meta SET version = 3")
        conn.commit()
        recording_before = _row_dict(conn, recording_id)
    finally:
        conn.close()
    return {
        "recording_id": recording_id, "spanning_id": spanning_id, "after_id": after_id,
        "recording_before": recording_before, "segments_before": segments_before,
    }


def _row_dict(conn: sqlite3.Connection, recording_id: str) -> dict[str, object]:
    cursor = conn.execute("SELECT * FROM recordings WHERE id = ?", (recording_id,))
    names = [d[0] for d in cursor.description]
    return dict(zip(names, cursor.fetchone()))


def test_version_3_archive_upgrades_without_changing_data_and_gates_legacy_relative_dates(
    harness: Harness, version_3_archive: dict[str, object]
) -> None:
    recording_id = version_3_archive["recording_id"]
    segments_before = version_3_archive["segments_before"]

    init_db(harness.settings.db_path)  # what the next start of the API or worker does

    conn = sqlite3.connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION
        assert _row_dict(conn, recording_id) == version_3_archive["recording_before"]  # nothing rewritten
        assert conn.execute(
            "SELECT COUNT(*) FROM task_candidates WHERE due_date_reference IS NOT NULL"
        ).fetchone()[0] == 0
    finally:
        conn.close()
    assert harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"] == segments_before

    tasks = {t["task_id"]: t for t in harness.get("/v1/tasks", recording_id=recording_id).json()["tasks"]}
    spanning = tasks[version_3_archive["spanning_id"]]
    assert spanning["due"] == {
        "text": "明日", "date": "2026-12-01", "basis": "relative_to_recording_time",
        "reference": "legacy_recording_start_date",
    }
    assert spanning["review"]["state"] == "accepted"
    # Legacy relative dates wait for the recheck instead of driving follow-ups.
    assert harness.get("/v1/follow-ups").json()["follow_ups"] == []


def test_recheck_rederives_legacy_dates_per_chunk_and_preserves_admin_state(
    harness: Harness, version_3_archive: dict[str, object]
) -> None:
    init_db(harness.settings.db_path)
    conn = sqlite3.connect(harness.settings.db_path)
    conn.row_factory = sqlite3.Row
    try:
        report = recheck_legacy_due_dates(conn, ZoneInfo("Asia/Tokyo"))
        assert (report.examined, report.cleared_date, report.changed_date, report.skipped) == (2, 1, 1, 0)
        again = recheck_legacy_due_dates(conn, ZoneInfo("Asia/Tokyo"))
        assert again.examined == 0  # idempotent
    finally:
        conn.close()

    tasks = {t["task_id"]: t for t in harness.get("/v1/tasks").json()["tasks"]}
    spanning = tasks[version_3_archive["spanning_id"]]
    assert spanning["due"] == {"text": "明日", "date": None, "basis": None, "reference": "chunk_spans_local_midnight"}
    assert (spanning["review"]["state"], spanning["review"]["note"]) == ("accepted", "確認済み")
    assert spanning["text"] == "明日までに送ります。"
    after = tasks[version_3_archive["after_id"]]
    assert after["due"]["date"] == "2026-12-02" and after["due"]["reference"] == "chunk_local_date"
    assert [f["task_id"] for f in harness.get("/v1/follow-ups").json()["follow_ups"]] == [after["task_id"]]


def test_recheck_counts_only_legacy_candidates_with_derived_dates(harness: Harness) -> None:
    _transcribed(harness, ["2026-12-02までに送ります。", "来週までに返します。"],
                 recorded_at="2026-11-30T10:00:00+09:00", seed=188)
    conn = sqlite3.connect(harness.settings.db_path)
    conn.row_factory = sqlite3.Row
    try:
        before = [tuple(row) for row in conn.execute("SELECT * FROM task_candidates")]
        assert len(before) == 2
        assert recheck_legacy_due_dates(conn, ZoneInfo("Asia/Tokyo")).examined == 0
        assert [tuple(row) for row in conn.execute("SELECT * FROM task_candidates")] == before
    finally:
        conn.close()


def test_new_receipt_with_unknown_time_does_not_outrank_dated_history(harness: Harness) -> None:
    dated = _transcribed(harness, ["合成の順序", "順序の対照"],
                         recorded_at="2026-11-30T10:00:00+09:00", seed=189)
    unknown = _transcribed(harness, ["合成の順序", "順序の対照"], seed=190)
    rows = harness.get("/v1/recordings").json()["recordings"]
    assert [row["recording_id"] for row in rows] == [dated, unknown]
