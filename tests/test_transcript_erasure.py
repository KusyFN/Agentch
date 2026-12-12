"""Recording-wide transcript erasure (FR-07). Synthetic audio and text only; no network."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest
from conftest import Harness, drop_schema_12_objects, standard_wav, texts_script

from agentch.db import SCHEMA_VERSION, init_db
from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider

_SECRET = "秘密の予算案"
_TEXTS = [f"{_SECRET}を明日までに送ります。", "共通の雑談です"]
_START = "2026-11-30T10:00:00+09:00"
_BASE = "/v1/admin/recordings/{}/transcript-erasure"


def _transcribed(harness: Harness, texts_for: list[str], *, seed: int) -> str:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    recording_id = harness.upload_ok(standard_wav(seed=seed), recorded_at=_START)
    texts[recording_id] = texts_for
    harness.drain(worker)
    return recording_id


def _preview(harness: Harness, recording_id: str, scope: str = "admin", body_id: str | None = None) -> Any:
    return harness.client.post(
        _BASE.format(recording_id) + "/preview", headers=harness.auth(scope),
        json={"recording_id": body_id or recording_id},
    )


def _confirm(harness: Harness, recording_id: str, token: str, scope: str = "admin", **extra: Any) -> Any:
    body = {"recording_id": recording_id, "preview_token": token, "confirm": True, **extra}
    return harness.client.post(_BASE.format(recording_id), headers=harness.auth(scope), json=body)


def _token(harness: Harness, recording_id: str) -> str:
    response = _preview(harness, recording_id)
    assert response.status_code == 200, response.text
    return response.json()["preview_token"]


def _rows(harness: Harness, sql: str, *params: object) -> list[tuple]:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _count(harness: Harness, table: str, recording_id: str) -> int:
    return _rows(harness, f"SELECT COUNT(*) FROM {table} WHERE recording_id = ?", recording_id)[0][0]


def _segment_id(harness: Harness, recording_id: str) -> int:
    return harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"][0]["citation"]["segment_id"]


def _seed_history(harness: Harness, recording_id: str) -> tuple[int, int]:
    """A human correction, a reviewed/completed task with notes and a named self speaker."""
    segment_id = _segment_id(harness, recording_id)
    admin = harness.auth("admin")
    assert harness.client.post(
        f"/v1/admin/recordings/{recording_id}/segments/{segment_id}/corrections", headers=admin,
        json={"text": f"{_SECRET}(訂正)", "note": "管理メモ"},
    ).status_code == 200
    assert harness.client.put(
        f"/v1/admin/recordings/{recording_id}/segments/{segment_id}/speaker", headers=admin, json={"label": "A"}
    ).status_code == 200
    assert harness.client.put(
        f"/v1/admin/recordings/{recording_id}/speakers/A", headers=admin, json={"display_name": "山田"}
    ).status_code == 200
    (task,) = harness.get("/v1/tasks", recording_id=recording_id).json()["tasks"]
    assert harness.client.patch(
        f"/v1/admin/tasks/{task['task_id']}", headers=admin,
        json={"review_state": "accepted", "note": "レビューメモ", "expected_revision_version": 1},
    ).status_code == 200
    assert harness.client.put(
        f"/v1/admin/tasks/{task['task_id']}/completion", headers=admin, json={"note": "完了メモ"}
    ).status_code == 200
    return segment_id, task["task_id"]


def test_erasure_removes_text_everywhere_and_keeps_audio_and_other_recordings(harness: Harness) -> None:
    target = _transcribed(harness, _TEXTS, seed=700)
    other = _transcribed(harness, ["共通の雑談です", "明後日までに確認します。"], seed=701)
    segment_id, task_id = _seed_history(harness, target)
    # A clock correction + due revalidation so task_due_revalidations has a row for the target.
    admin = harness.auth("admin")
    assert harness.client.post(
        f"/v1/admin/recordings/{target}/clock-corrections", headers=admin,
        json={"start": "2026-11-29T10:00:00+09:00", "reason": "synthetic", "expected_revision": 0},
    ).status_code == 200
    assert harness.client.post(
        f"/v1/admin/tasks/{task_id}/due-revalidation", headers=admin, json={"expected_clock_revision": 1}
    ).status_code == 200
    other_view = harness.get(f"/v1/recordings/{other}").json()
    other_segments = harness.get(f"/v1/recordings/{other}/segments").json()
    other_tasks = harness.get("/v1/tasks", recording_id=other).json()
    audio_before = _rows(harness, "SELECT * FROM audio_files ORDER BY id")
    expiry_before = _rows(harness, "SELECT id, audio_expires_at_ms, content_sha256 FROM recordings ORDER BY id")
    usage_before = _rows(harness, "SELECT * FROM usage_events ORDER BY id")

    preview = _preview(harness, target).json()
    assert preview["would_erase"] == {
        "segments": 2, "segment_revisions": 1, "tasks": 1, "task_due_revalidations": 1, "speakers": 1,
    }
    assert _SECRET not in json.dumps(preview) and "山田" not in json.dumps(preview)
    assert _token(harness, target) == preview["preview_token"]  # stable while unchanged
    harness.clock.advance(days=3)
    assert _token(harness, target) == preview["preview_token"]  # no time dependence

    response = _confirm(harness, target, preview["preview_token"])
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["changed"] is True
    assert result["erasure"]["erased_counts"]["segments"] == 2
    for table in ("segments", "segment_revisions", "task_candidates", "recording_speakers"):
        assert _count(harness, table, target) == 0, table
    assert _rows(harness, "SELECT COUNT(*) FROM task_due_revalidations")[0][0] == 0
    assert _rows(harness, "PRAGMA foreign_key_check") == []
    # Audio, deadlines, dedup hash and cost audit untouched.
    assert _rows(harness, "SELECT * FROM audio_files ORDER BY id") == audio_before
    assert _rows(harness, "SELECT id, audio_expires_at_ms, content_sha256 FROM recordings ORDER BY id") == expiry_before
    assert _rows(harness, "SELECT * FROM usage_events ORDER BY id") == usage_before

    view = harness.get(f"/v1/recordings/{target}").json()
    assert view["segment_count"] == 0 and view["speakers"] == [] and view["status"] == "transcribed"
    assert view["transcript_erasure"]["erasure_id"] == result["erasure"]["erasure_id"]
    assert view["transcript_erasure"]["segments_erased"] == 2
    assert harness.get(f"/v1/recordings/{target}/segments").json()["segments"] == []
    assert harness.get(f"/v1/recordings/{target}/segments/{segment_id}").status_code == 404
    assert harness.get(f"/v1/recordings/{target}/segments/{segment_id}/revisions/1").status_code == 404
    assert harness.get("/v1/tasks", recording_id=target).json()["tasks"] == []
    for q in (_SECRET, "訂正", "山田"):
        for source in ("current", "original"):
            assert harness.search(q, text_source=source)["results"] == []
    all_text = json.dumps([harness.get("/v1/recordings").json(), harness.get("/v1/tasks").json(),
                           harness.get("/v1/follow-ups").json(), view])
    for secret in (_SECRET, "管理メモ", "レビューメモ", "完了メモ", "山田"):
        assert secret not in all_text
    assert f"{target}/segments" not in all_text  # no stale citations
    server = McpServer(harness.client, harness.tokens["read"])
    for name, args in (("search_transcripts", {"query": _SECRET}), ("get_transcript", {"recording_id": target}),
                       ("list_task_candidates", {"recording_id": target})):
        reply = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                       "params": {"name": name, "arguments": args}})
        assert reply is not None and _SECRET not in json.dumps(reply)
        assert f"{target}/segments" not in json.dumps(reply)

    # The other recording is untouched (shared text still searchable there).
    assert harness.get(f"/v1/recordings/{other}").json() == other_view
    assert harness.get(f"/v1/recordings/{other}/segments").json() == other_segments
    assert harness.get("/v1/tasks", recording_id=other).json() == other_tasks
    found = harness.search("共通")["results"]
    assert {r["citation"]["recording_id"] for r in found} == {other}


def test_admin_scope_exact_id_and_no_get_deletion(harness: Harness) -> None:
    target = _transcribed(harness, _TEXTS, seed=710)
    other = _transcribed(harness, ["別件"], seed=711)
    token = _token(harness, target)
    for scope in ("read", "ingest"):
        assert _preview(harness, target, scope=scope).status_code == 403
        assert _confirm(harness, target, token, scope=scope).status_code == 403
    assert harness.get(_BASE.format(target), scope="admin").status_code == 405
    assert harness.client.delete(_BASE.format(target), headers=harness.auth("admin")).status_code == 405
    assert _preview(harness, target, body_id=other).status_code == 422
    assert harness.client.post(
        _BASE.format(target), headers=harness.auth("admin"),
        json={"recording_id": other, "preview_token": token, "confirm": True},
    ).status_code == 422
    assert _confirm(harness, target, token, confirm=False).status_code == 422
    assert harness.client.post(
        _BASE.format(target), headers=harness.auth("admin"),
        json={"recording_id": target, "preview_token": token, "confirm": 1},
    ).status_code == 422
    # Another recording's token does not authorize this one.
    assert _confirm(harness, target, _token(harness, other)).status_code == 409
    missing = "rec_" + "0" * 32
    assert _preview(harness, missing).status_code == 404
    assert _count(harness, "segments", target) == 2 and _count(harness, "segments", other) == 1


def test_stale_preview_is_rejected_and_changes_nothing(harness: Harness) -> None:
    target = _transcribed(harness, _TEXTS, seed=720)
    token = _token(harness, target)
    segment_id = _segment_id(harness, target)
    assert harness.client.post(
        f"/v1/admin/recordings/{target}/segments/{segment_id}/corrections", headers=harness.auth("admin"),
        json={"text": "新しい訂正"},
    ).status_code == 200
    response = _confirm(harness, target, token)
    assert response.status_code == 409 and "stale_preview" in response.text
    assert _count(harness, "segments", target) == 2 and _count(harness, "segment_revisions", target) == 1
    (task,) = harness.get("/v1/tasks", recording_id=target).json()["tasks"]
    token = _token(harness, target)
    assert harness.client.patch(
        f"/v1/admin/tasks/{task['task_id']}", headers=harness.auth("admin"),
        json={"review_state": "dismissed", "expected_revision_version": 1},
    ).status_code == 200
    assert _confirm(harness, target, token).status_code == 409  # task review changed the selection
    assert _rows(harness, "SELECT COUNT(*) FROM transcript_erasures")[0][0] == 0


def test_note_only_change_in_same_millisecond_makes_preview_stale(harness: Harness) -> None:
    """The clock never moves here: only a note changes, no status, timestamp, id or version."""
    target = _transcribed(harness, _TEXTS, seed=725)
    _, task_id = _seed_history(harness, target)
    admin = harness.auth("admin")
    fingerprinted = """SELECT review_state, reviewed_at_ms, completed_at_ms, review_evidence_version,
                              due_clock_revision FROM task_candidates WHERE id = ?"""

    token = _token(harness, target)
    before = _rows(harness, fingerprinted, task_id)
    assert harness.client.patch(
        f"/v1/admin/tasks/{task_id}", headers=admin,
        json={"review_state": "accepted", "note": "別のレビューメモ", "expected_revision_version": 1},
    ).status_code == 200
    assert _rows(harness, fingerprinted, task_id) == before  # the old fingerprint alone could not see it
    response = _confirm(harness, target, token)
    assert response.status_code == 409 and "stale_preview" in response.text

    token = _token(harness, target)
    assert harness.client.put(  # completed_at_ms is kept (COALESCE); only completion_note changes
        f"/v1/admin/tasks/{task_id}/completion", headers=admin, json={"note": "別の完了メモ"}
    ).status_code == 200
    assert _rows(harness, fingerprinted, task_id) == before
    assert _confirm(harness, target, token).status_code == 409

    token = _token(harness, target)
    assert harness.client.put(  # same-millisecond rename: name_updated_at_ms is unchanged
        f"/v1/admin/recordings/{target}/speakers/A", headers=admin, json={"display_name": "佐藤"}
    ).status_code == 200
    assert _confirm(harness, target, token).status_code == 409
    assert _count(harness, "task_candidates", target) == 1
    assert _rows(harness, "SELECT COUNT(*) FROM transcript_erasures")[0][0] == 0
    # A fresh preview of the unchanged state still erases.
    assert _confirm(harness, target, _token(harness, target)).status_code == 200


def test_cross_recording_links_fail_closed_and_change_neither_recording(harness: Harness) -> None:
    target = _transcribed(harness, _TEXTS, seed=726)
    other = _transcribed(harness, ["別件の会話"], seed=727)
    token = _token(harness, target)
    target_segment = _segment_id(harness, target)
    conn = sqlite3.connect(harness.settings.db_path)
    try:  # synthetic legacy inconsistency: a revision labelled `other` citing a `target` segment
        conn.execute(
            """INSERT INTO segment_revisions (segment_id, recording_id, version, action, text, text_norm,
                   created_at_ms) VALUES (?, ?, 1, 'correct', '他の録音の訂正', '他の録音の訂正', 0)""",
            (target_segment, other),
        )
        conn.commit()
    finally:
        conn.close()
    tables = ("segments", "segment_revisions", "task_candidates", "recording_speakers", "task_due_revalidations",
              "transcript_mutations")
    dump = {t: _rows(harness, f"SELECT * FROM {t} ORDER BY rowid") for t in tables}

    for recording_id in (target, other):
        response = _preview(harness, recording_id)
        assert response.status_code == 409 and "inconsistent_transcript_links" in response.text
    response = _confirm(harness, target, token)
    assert response.status_code == 409 and "inconsistent_transcript_links" in response.text
    assert {t: _rows(harness, f"SELECT * FROM {t} ORDER BY rowid") for t in tables} == dump
    assert _rows(harness, "SELECT COUNT(*) FROM transcript_erasures")[0][0] == 0


def test_unsafe_job_states_are_refused(harness: Harness) -> None:
    queued = harness.upload_ok(standard_wav(seed=730))
    assert _preview(harness, queued).status_code == 409
    done = _transcribed(harness, _TEXTS, seed=731)
    token = _token(harness, done)
    conn = sqlite3.connect(harness.settings.db_path)
    try:  # a failed (retryable) recording is not erasable in this slice
        conn.execute("UPDATE jobs SET status = 'failed' WHERE recording_id = ?", (done,))
        conn.execute("UPDATE recordings SET status = 'failed' WHERE id = ?", (done,))
        conn.commit()
    finally:
        conn.close()
    response = _confirm(harness, done, token)
    assert response.status_code == 409 and "recording_not_erasable" in response.text
    assert _count(harness, "segments", done) == 2


def test_duplicate_confirm_is_idempotent_and_nothing_repopulates(harness: Harness) -> None:
    target = _transcribed(harness, _TEXTS, seed=740)
    segment_id, task_id = _seed_history(harness, target)
    token = _token(harness, target)
    first = _confirm(harness, target, token).json()
    again = _confirm(harness, target, token)
    assert again.status_code == 200 and again.json() == {**first, "changed": False}
    assert _preview(harness, target).json()["already_erased"] is True
    assert _rows(harness, "SELECT COUNT(*) FROM transcript_erasures")[0][0] == 1

    # Dedup by bytes and Idempotency-Key returns the same recording and does not re-transcribe.
    duplicate = harness.upload(standard_wav(seed=740))
    assert duplicate.status_code in (200, 202) and duplicate.json()["agentch"]["recording_id"] == target
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script({target: _TEXTS})))
    harness.drain(worker)
    assert _count(harness, "segments", target) == 0
    job = harness.job_for(target)
    assert harness.client.post(f"/v1/admin/jobs/{job['job_id']}/retry", headers=harness.auth("admin")).status_code == 409

    # Public admin routes cannot resurrect speakers, segments, revisions or tasks.
    admin = harness.auth("admin")
    assert harness.client.put(f"/v1/admin/recordings/{target}/speakers/A", headers=admin,
                              json={"display_name": "x"}).status_code == 404
    assert harness.client.put(f"/v1/admin/recordings/{target}/self-speaker", headers=admin,
                              json={"label": "A"}).status_code == 404
    assert harness.client.put(f"/v1/admin/recordings/{target}/segments/{segment_id}/speaker", headers=admin,
                              json={"label": "B"}).status_code == 404
    assert harness.client.post(f"/v1/admin/recordings/{target}/segments/{segment_id}/corrections", headers=admin,
                               json={"text": "x"}).status_code == 404
    assert harness.client.delete(f"/v1/admin/tasks/{task_id}/completion", headers=admin).status_code == 404
    assert harness.client.patch(f"/v1/admin/tasks/{task_id}", headers=admin,
                                json={"review_state": "pending"}).status_code == 404

    # Database guards: no insert path can repopulate, the marker cannot be undone, status is fixed.
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        chunk_id = conn.execute("SELECT id FROM chunks WHERE recording_id = ? LIMIT 1", (target,)).fetchone()[0]
        for sql, params in (
            ("INSERT INTO segments (recording_id, chunk_id, start_ms, end_ms, text, text_norm) VALUES (?, ?, 0, 1, 'x', 'x')",
             (target, chunk_id)),
            ("INSERT INTO recording_speakers (recording_id, label, speaker_id) VALUES (?, 'A', 'spk_x')", (target,)),
            ("DELETE FROM transcript_erasures WHERE recording_id = ?", (target,)),
            ("UPDATE transcript_erasures SET segments_erased = 0 WHERE recording_id = ?", (target,)),
            ("UPDATE recordings SET status = 'queued' WHERE id = ?", (target,)),
        ):
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(sql, params)
    finally:
        conn.close()

    init_db(harness.settings.db_path)  # reopen keeps the erasure
    assert harness.get(f"/v1/recordings/{target}").json()["transcript_erasure"]["erasure_id"] == (
        first["erasure"]["erasure_id"]
    )


def test_failure_mid_erasure_rolls_back_everything(harness: Harness) -> None:
    target = _transcribed(harness, _TEXTS, seed=750)
    _seed_history(harness, target)
    token = _token(harness, target)
    tables = ("segments", "segment_revisions", "task_candidates", "recording_speakers")
    before = {t: _count(harness, t, target) for t in tables}
    conn = sqlite3.connect(harness.settings.db_path)
    try:  # synthetic fault: the segment delete fails after tasks and revisions were deleted
        conn.execute("CREATE TRIGGER fault BEFORE DELETE ON segments BEGIN SELECT RAISE(ABORT, 'fault'); END")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(sqlite3.IntegrityError):
        _confirm(harness, target, token)
    assert {t: _count(harness, t, target) for t in tables} == before
    assert _rows(harness, "SELECT COUNT(*) FROM transcript_erasures")[0][0] == 0
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        conn.execute("DROP TRIGGER fault")
        conn.commit()
    finally:
        conn.close()
    assert _confirm(harness, target, token).status_code == 200  # same unchanged preview still valid


def test_populated_version_8_archive_upgrades_unchanged_then_erases(harness: Harness) -> None:
    target = _transcribed(harness, _TEXTS, seed=760)
    other = _transcribed(harness, ["別件の会話"], seed=761)
    _seed_history(harness, target)
    views = {r: harness.get(f"/v1/recordings/{r}").json() for r in (target, other)}
    tasks = harness.get("/v1/tasks").json()
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        drop_schema_12_objects(conn)  # first: its mutation triggers also match the pattern below
        for name in ("segments_erased_recording", "segment_revisions_erased_recording",
                     "task_candidates_erased_recording", "recording_speakers_erased_recording",
                     "recordings_erased_status_fixed", "transcript_erasures_no_update",
                     "transcript_erasures_no_delete"):
            conn.execute(f"DROP TRIGGER {name}")
        for (name,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger' AND (name LIKE '%\\_mutation\\_%' ESCAPE '\\' "
            "OR tbl_name = 'transcript_mutations')"
        ).fetchall():
            conn.execute(f"DROP TRIGGER {name}")
        conn.execute("DROP TABLE transcript_mutations")
        conn.execute("DROP TABLE transcript_erasures")
        conn.execute("UPDATE schema_meta SET version = 8")
        conn.commit()
        dump_before = {t: conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()
                       for t in ("recordings", "segments", "segment_revisions", "task_candidates",
                                 "recording_speakers", "audio_files", "jobs", "usage_events")}
    finally:
        conn.close()

    init_db(harness.settings.db_path)

    conn = sqlite3.connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 15
        for table, rows in dump_before.items():
            assert conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall() == rows, table
        assert conn.execute("SELECT COUNT(*) FROM transcript_erasures").fetchone()[0] == 0
    finally:
        conn.close()
    for recording_id, view in views.items():
        assert harness.get(f"/v1/recordings/{recording_id}").json() == view
    assert harness.get("/v1/tasks").json() == tasks
    assert _confirm(harness, target, _token(harness, target)).status_code == 200
    assert harness.get(f"/v1/recordings/{other}").json() == views[other]
