"""Explicit admin task cancellation/restore (FR-06.4 slice, schema 12). Synthetic data only; no network."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from conftest import Harness, drop_schema_12_objects
from test_follow_ups import seeded  # noqa: F401  (fixture)

from conftest import standard_wav, texts_script
from test_speakers_and_tasks import SequenceDiarizer

from agentch import segment_erasure, task_cancellation
from agentch.db import CANCELLATION_SCHEMA, SCHEMA_VERSION, connect, init_db, transaction
from agentch.providers import FakeTranscriptionProvider
from agentch.mcp_server import McpServer

_REASON = "非公開の取消理由"


def _change(harness: Harness, task_id: int, action: str, expected: int | None, *, reason: str | None = _REASON,
            scope: str = "admin") -> Any:
    body: dict[str, Any] = {}
    if expected is not None:
        body["expected_revision"] = expected
    if reason is not None:
        body["reason"] = reason
    return harness.client.post(f"/v1/admin/tasks/{task_id}/{action}", headers=harness.auth(scope), json=body)


def _ok(harness: Harness, task_id: int, action: str, expected: int) -> dict[str, Any]:
    response = _change(harness, task_id, action, expected)
    assert response.status_code == 200, response.text
    return response.json()


def _code(response: Any) -> tuple[int, str]:
    return response.status_code, response.json()["detail"]["code"]


def _ids(items: list[dict[str, Any]]) -> list[int]:
    return [i["task_id"] for i in items]


def _follow_up_ids(harness: Harness, **params: Any) -> list[int]:
    return _ids(harness.get("/v1/follow-ups", **params).json()["follow_ups"])


def _tasks(harness: Harness, **params: Any) -> list[dict[str, Any]]:
    response = harness.get("/v1/tasks", **params)
    assert response.status_code == 200, response.text
    return response.json()["tasks"]


def _events(harness: Harness) -> list[tuple]:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        return conn.execute("SELECT task_id, revision, action FROM task_cancellation_events ORDER BY id").fetchall()
    finally:
        conn.close()


def test_cancel_excludes_before_paging_and_restore_returns_with_safe_status(harness: Harness, seeded: dict) -> None:
    task_id = seeded["overdue_3"]  # first follow-up item
    before_follow = next(i for i in harness.get("/v1/follow-ups").json()["follow_ups"] if i["task_id"] == task_id)
    all_before = _ids(_tasks(harness, limit=200))
    assert before_follow["cancellation"] == {"status": "active", "revision": 0, "changed_at": None}

    result = _ok(harness, task_id, "cancel", 0)
    assert result["changed"] is True
    assert result["cancellation"] == {"status": "canceled", "revision": 1, "changed_at": "2026-12-01T03:00:00.000Z"}
    assert result["cancellation_history"] == [
        {"revision": 1, "action": "cancel", "reason": _REASON, "created_at": "2026-12-01T03:00:00.000Z"}]
    # Original wording, citation, due date, review and completion are untouched.
    for key in ("text", "source", "due", "due_revalidation", "review", "completion", "owner"):
        assert result[key] == before_follow[key], key

    # Excluded in SQL before LIMIT: page 1 of size 1 is the next task, and no page is short.
    assert _follow_up_ids(harness, limit=1)[0] == seeded["extracted"]
    assert task_id not in _follow_up_ids(harness)
    walked, offset = [], 0
    while offset is not None:
        body = harness.get("/v1/tasks", limit=2, offset=offset).json()
        assert len(body["tasks"]) == 2 or body["next_offset"] is None
        walked += _ids(body["tasks"])
        offset = body["next_offset"]
    assert walked == [t for t in all_before if t != task_id]
    assert task_id not in _ids(_tasks(harness, completion="open"))
    assert task_id not in _ids(_tasks(harness, review_state="pending"))

    canceled = _tasks(harness, cancellation="canceled")
    assert _ids(canceled) == [task_id]
    assert canceled[0]["cancellation"]["status"] == "canceled"
    assert set(_ids(_tasks(harness, cancellation="all", limit=200))) == set(all_before)
    assert _REASON not in json.dumps(harness.get("/v1/tasks", cancellation="all", limit=200).json())
    assert harness.get("/v1/tasks", cancellation="deleted").status_code == 422

    restored = _ok(harness, task_id, "restore", 1)
    assert restored["cancellation"]["status"] == "active" and restored["cancellation"]["revision"] == 2
    assert [h["action"] for h in restored["cancellation_history"]] == ["cancel", "restore"]
    after = next(i for i in harness.get("/v1/follow-ups").json()["follow_ups"] if i["task_id"] == task_id)
    assert after["change_key"] == before_follow["change_key"]
    assert {k: after[k] for k in ("text", "source", "review", "completion")} == {
        k: before_follow[k] for k in ("text", "source", "review", "completion")}


def test_transition_rules_revisions_and_idempotency(harness: Harness, seeded: dict) -> None:
    admin = harness.auth("admin")
    accepted, dismissed = seeded["upcoming_accepted"], seeded["dismissed"]

    assert _code(_change(harness, dismissed, "cancel", 0)) == (409, "task_dismissed")
    assert harness.client.put(f"/v1/admin/tasks/{accepted}/completion", headers=admin, json={}).status_code == 200
    assert _code(_change(harness, accepted, "cancel", 0)) == (409, "task_completed")
    assert harness.client.delete(f"/v1/admin/tasks/{accepted}/completion", headers=admin).status_code == 200
    assert _events(harness) == []

    # Restore of an active task and a repeated cancel at the current revision append nothing.
    assert _ok(harness, accepted, "restore", 0)["changed"] is False
    assert _ok(harness, accepted, "cancel", 0)["changed"] is True
    again = _ok(harness, accepted, "cancel", 1)
    assert again["changed"] is False and again["cancellation"]["revision"] == 1
    # A stale revision (e.g. a retry or a second admin) is a conflict and appends nothing.
    assert _code(_change(harness, accepted, "cancel", 0)) == (409, "task_cancellation_conflict")
    assert _code(_change(harness, accepted, "restore", 0)) == (409, "task_cancellation_conflict")
    assert _events(harness) == [(accepted, 1, "cancel")]

    # While canceled: completion and review are refused; nothing changes.
    assert _code(harness.client.put(f"/v1/admin/tasks/{accepted}/completion", headers=admin, json={})) == (
        409, "task_canceled")
    assert _code(harness.client.patch(f"/v1/admin/tasks/{accepted}", headers=admin,
                                      json={"review_state": "dismissed"})) == (409, "task_canceled")
    view = harness.get(f"/v1/admin/tasks/{accepted}/cancellations", scope="admin").json()
    assert view["review"]["state"] == "accepted" and view["completion"]["status"] == "open"

    # Restore keeps the accepted review exactly; completion is possible again only after it.
    restored = _ok(harness, accepted, "restore", 1)
    assert restored["review"] == view["review"]
    assert harness.client.put(f"/v1/admin/tasks/{accepted}/completion", headers=admin, json={}).status_code == 200
    assert _events(harness) == [(accepted, 1, "cancel"), (accepted, 2, "restore")]

    assert _code(_change(harness, 999999, "cancel", 0)) == (404, "task_not_found")
    assert harness.get("/v1/admin/tasks/999999/cancellations", scope="admin").status_code == 404
    assert _change(harness, accepted, "cancel", None).status_code == 422  # expected_revision required
    assert _change(harness, accepted, "cancel", -1).status_code == 422
    assert harness.client.post(f"/v1/admin/tasks/{accepted}/cancel", headers=admin,
                               json={"expected_revision": 2, "extra": 1}).status_code == 422
    # Strict integer: a boolean (True == 1 in Python), a string or a float is never a revision.
    assert harness.client.delete(f"/v1/admin/tasks/{accepted}/completion", headers=admin).status_code == 200
    _ok(harness, accepted, "cancel", 2)
    for bogus in (True, False, "3", 3.0):
        assert _change(harness, accepted, "restore", bogus).status_code == 422, bogus  # type: ignore[arg-type]
    conn = connect(harness.settings.db_path)
    try:
        with transaction(conn), pytest.raises(TypeError):
            task_cancellation.apply(conn, accepted, "restore", expected_revision=True, reason=None, now_ms=1,
                                    token_id=None)
    finally:
        conn.close()
    assert _events(harness)[-1] == (accepted, 3, "cancel")


def test_database_guard_refuses_duplicate_or_invalid_transitions(harness: Harness, seeded: dict) -> None:
    task_id = seeded["extracted"]
    _ok(harness, task_id, "cancel", 0)
    conn = connect(harness.settings.db_path)
    try:
        rid = conn.execute("SELECT recording_id FROM task_candidates WHERE id = ?", (task_id,)).fetchone()[0]
        insert = ("INSERT INTO task_cancellation_events (task_id, recording_id, revision, action, created_at_ms) "
                  "VALUES (?, ?, ?, ?, 1)")
        for revision, action in ((1, "restore"), (2, "cancel"), (3, "restore")):  # duplicate, repeat, gap
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(insert, (task_id, rid, revision, action))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(insert, (task_id, "rec_" + "f" * 32, 2, "restore"))  # wrong recording
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(insert, (seeded["dismissed"], rid, 1, "cancel"))
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE task_cancellation_events SET reason = 'x'")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE task_candidates SET review_state = 'accepted' WHERE id = ?", (task_id,))
    finally:
        conn.close()
    assert _events(harness) == [(task_id, 1, "cancel")]


def test_endpoints_require_admin_scope(harness: Harness, seeded: dict) -> None:
    task_id = seeded["extracted"]
    for action in ("cancel", "restore"):
        for scope in ("read", "ingest"):
            assert _change(harness, task_id, action, 0, scope=scope).status_code == 403
        assert harness.client.post(f"/v1/admin/tasks/{task_id}/{action}", json={"expected_revision": 0}).status_code == 401
    for scope in ("read", "ingest"):
        assert harness.get(f"/v1/admin/tasks/{task_id}/cancellations", scope=scope).status_code == 403
    assert _events(harness) == []


def test_restore_never_makes_stale_transcript_or_due_evidence_fresh(harness: Harness, seeded: dict) -> None:
    task_id = seeded["extracted"]
    admin = harness.auth("admin")
    task = next(t for t in _tasks(harness) if t["task_id"] == task_id)
    rid, sid = task["source"]["recording_id"], task["source"]["segment_id"]
    assert harness.client.post(f"/v1/admin/recordings/{rid}/segments/{sid}/corrections", headers=admin,
                               json={"text": "訂正文", "expected_version": 0}).status_code == 200
    assert harness.client.post(f"/v1/admin/recordings/{rid}/clock-corrections", headers=admin, json={
        "start": "2026-11-29T10:00:00+09:00", "reason": "synthetic", "expected_revision": 0}).status_code == 200
    held = next(t for t in _tasks(harness) if t["task_id"] == task_id)
    assert held["source"]["evidence"]["needs_recheck"] is True
    assert held["due_revalidation"]["needs_revalidation"] is True

    _ok(harness, task_id, "cancel", 0)
    restored = _ok(harness, task_id, "restore", 1)
    for key in ("text", "due", "due_revalidation", "review", "completion"):
        assert restored[key] == held[key], key
    assert restored["source"]["evidence"] == held["source"]["evidence"]
    assert task_id not in _follow_up_ids(harness, overdue_days=30, due_within_days=30)


def test_mcp_lists_canceled_tasks_read_only_without_reason(harness: Harness, seeded: dict) -> None:
    task_id = seeded["far_future"]
    _ok(harness, task_id, "cancel", 0)
    server = McpServer(harness.client, harness.tokens["read"])

    def call(arguments: dict[str, Any], name: str = "list_task_candidates") -> dict[str, Any]:
        response = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                          "params": {"name": name, "arguments": arguments}})
        assert response is not None and response["result"]["isError"] is False
        return json.loads(response["result"]["content"][0]["text"])

    assert task_id not in _ids(call({"limit": 200})["tasks"])
    canceled = call({"cancellation": "canceled"})
    assert _ids(canceled["tasks"]) == [task_id] and _REASON not in json.dumps(canceled)
    assert task_id not in _ids(call({"overdue_days": 30, "due_within_days": 30}, "list_follow_ups")["follow_ups"])
    tools = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
    schema = next(t for t in tools if t["name"] == "list_task_candidates")["inputSchema"]
    assert schema["properties"]["cancellation"]["enum"] == ["active", "canceled", "all"]
    assert all(t["annotations"]["readOnlyHint"] for t in tools)


def _segment_erasure(harness: Harness, rid: str, sid: int) -> tuple[str, str]:
    base = f"/v1/admin/recordings/{rid}/segments/{sid}/erasure"
    token = harness.client.post(base + "/preview", headers=harness.auth("admin"),
                                json={"recording_id": rid, "segment_id": sid}).json()["preview_token"]
    return base, token


def test_cancel_makes_erasure_previews_stale_and_erasure_deletes_events(harness: Harness, seeded: dict) -> None:
    task_id = seeded["extracted"]
    task = next(t for t in _tasks(harness) if t["task_id"] == task_id)
    rid, sid = task["source"]["recording_id"], task["source"]["segment_id"]
    admin = harness.auth("admin")

    base, token = _segment_erasure(harness, rid, sid)
    _ok(harness, task_id, "cancel", 0)  # changes only the event log, yet the preview is stale
    stale = harness.client.post(base, headers=admin, json={"recording_id": rid, "segment_id": sid,
                                                           "preview_token": token, "confirm": True})
    assert _code(stale) == (409, "stale_preview")
    wide = f"/v1/admin/recordings/{rid}/transcript-erasure"
    wide_token = harness.client.post(wide + "/preview", headers=admin, json={"recording_id": rid}).json()["preview_token"]
    _ok(harness, task_id, "restore", 1)
    assert _code(harness.client.post(wide, headers=admin, json={
        "recording_id": rid, "preview_token": wide_token, "confirm": True})) == (409, "stale_preview")
    _ok(harness, task_id, "cancel", 2)
    assert len(_events(harness)) == 3

    base, token = _segment_erasure(harness, rid, sid)
    done = harness.client.post(base, headers=admin, json={"recording_id": rid, "segment_id": sid,
                                                          "preview_token": token, "confirm": True})
    assert done.status_code == 200, done.text
    assert _events(harness) == []
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM task_cancellation_events WHERE reason IS NOT NULL").fetchone()[0] == 0
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()
    assert _code(_change(harness, task_id, "restore", 3)) == (404, "task_not_found")


def test_recording_wide_erasure_deletes_events_and_keeps_other_recordings(harness: Harness, seeded: dict) -> None:
    task_id = seeded["upcoming_accepted"]
    rid = next(t for t in _tasks(harness) if t["task_id"] == task_id)["source"]["recording_id"]
    _ok(harness, task_id, "cancel", 0)
    admin = harness.auth("admin")
    wide = f"/v1/admin/recordings/{rid}/transcript-erasure"
    preview = harness.client.post(wide + "/preview", headers=admin, json={"recording_id": rid}).json()
    assert _REASON not in json.dumps(preview)
    assert harness.client.post(wide, headers=admin, json={
        "recording_id": rid, "preview_token": preview["preview_token"], "confirm": True}).status_code == 200
    assert _events(harness) == []
    assert _tasks(harness, cancellation="all") == []


def test_manifest_replay_removes_events_from_a_restored_backup(harness: Harness, seeded: dict, tmp_path: Path) -> None:
    task_id = seeded["extracted"]
    task = next(t for t in _tasks(harness) if t["task_id"] == task_id)
    rid, sid = task["source"]["recording_id"], task["source"]["segment_id"]
    _ok(harness, task_id, "cancel", 0)
    backup = tmp_path / "backup.sqlite3"
    src, out = sqlite3.connect(harness.settings.db_path), sqlite3.connect(backup)
    try:
        src.backup(out)
    finally:
        src.close()
        out.close()

    base, token = _segment_erasure(harness, rid, sid)
    assert harness.client.post(base, headers=harness.auth("admin"), json={
        "recording_id": rid, "segment_id": sid, "preview_token": token, "confirm": True}).status_code == 200
    conn = connect(harness.settings.db_path)
    try:
        doc = segment_erasure.export_manifest(conn)
    finally:
        conn.close()
    assert _REASON not in json.dumps(doc, ensure_ascii=False)

    conn = connect(backup)
    try:
        assert conn.execute("SELECT COUNT(*) FROM task_cancellation_events").fetchone()[0] == 1
        with transaction(conn):
            report = segment_erasure.apply_manifest(conn, doc, now_ms=1)
        assert report["segments_erased"] == [{"recording_id": rid, "segment_id": sid}]
        assert conn.execute("SELECT COUNT(*) FROM task_cancellation_events").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM task_candidates WHERE segment_id = ?", (sid,)).fetchone()[0] == 0
    finally:
        conn.close()


def test_cross_linked_cancellation_event_fails_closed_for_every_erasure(harness: Harness, seeded: dict) -> None:
    """A corrupt event of a task of recording B labelled with recording A (never written by this
    codebase) must not let erasing A silently delete B's cancellation and reopen the task."""
    rid_a = next(t for t in _tasks(harness) if t["task_id"] == seeded["extracted"])["source"]["recording_id"]
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(
        FakeTranscriptionProvider(script=texts_script(texts)), diarizer=SequenceDiarizer(["c1", "c2"]))
    rid_b = harness.upload_ok(standard_wav(seed=71), recorded_at="2026-11-30T11:00:00+09:00")
    texts[rid_b] = ["資料は明日までに私が送ります。", "よろしくお願いします"]
    harness.drain(worker)
    task_b = next(t for t in _tasks(harness, limit=200) if t["source"]["recording_id"] == rid_b)
    tid_b, sid_b = task_b["task_id"], task_b["source"]["segment_id"]
    assert rid_a != rid_b

    conn = connect(harness.settings.db_path)
    try:
        conn.execute("DROP TRIGGER task_cancellation_events_guard")
        conn.execute("INSERT INTO task_cancellation_events (task_id, recording_id, revision, action, created_at_ms) "
                     "VALUES (?, ?, 1, 'cancel', 1)", (tid_b, rid_a))
        conn.executescript(CANCELLATION_SCHEMA)  # guard back in place
    finally:
        conn.close()
    before = _events(harness)
    assert tid_b in _ids(_tasks(harness, cancellation="canceled"))

    admin = harness.auth("admin")
    for rid in (rid_a, rid_b):
        preview = harness.client.post(f"/v1/admin/recordings/{rid}/transcript-erasure/preview", headers=admin,
                                      json={"recording_id": rid})
        assert _code(preview) == (409, "inconsistent_transcript_links"), rid
    seg = harness.client.post(f"/v1/admin/recordings/{rid_b}/segments/{sid_b}/erasure/preview", headers=admin,
                              json={"recording_id": rid_b, "segment_id": sid_b})
    assert _code(seg) == (409, "inconsistent_transcript_links")

    conn = connect(harness.settings.db_path)
    try:
        sha_a = conn.execute("SELECT content_sha256 FROM recordings WHERE id = ?", (rid_a,)).fetchone()[0]
        chunk_index, start_ms, end_ms = conn.execute(
            "SELECT c.chunk_index, s.start_ms, s.end_ms FROM segments AS s JOIN chunks AS c ON c.id = s.chunk_id "
            "WHERE s.id = ?", (sid_b,)).fetchone()
        doc = {"format": segment_erasure.MANIFEST_FORMAT, "version": segment_erasure.MANIFEST_VERSION,
               "id_floors": {},
               "recordings": [{"recording_id": rid_a, "erasure_id": "era_" + "a" * 32, "content_sha256": sha_a}],
               "segments": [{"recording_id": rid_b, "segment_id": sid_b, "erasure_id": "ser_" + "b" * 32,
                             "chunk_index": chunk_index, "start_ms": start_ms, "end_ms": end_ms}]}
        with pytest.raises(segment_erasure.ManifestError) as raised:
            with transaction(conn):
                segment_erasure.apply_manifest(conn, doc, now_ms=1)
        assert {p["problem"] for p in raised.value.problems} == {"inconsistent_transcript_links"}
        assert len(raised.value.problems) == 2
    finally:
        conn.close()
    assert _events(harness) == before
    assert tid_b in _ids(_tasks(harness, cancellation="canceled"))


def test_populated_version_11_archive_upgrades_unchanged_then_cancels(harness: Harness, seeded: dict) -> None:
    tasks_before = harness.get("/v1/tasks", limit=200).json()
    follow_before = harness.get("/v1/follow-ups").json()
    db = harness.settings.db_path
    conn = sqlite3.connect(db)
    try:
        drop_schema_12_objects(conn)
        conn.execute("UPDATE schema_meta SET version = 11")
        conn.commit()
        dump = conn.execute("SELECT * FROM task_candidates ORDER BY id").fetchall()
    finally:
        conn.close()

    init_db(db)
    init_db(db)  # idempotent reopen

    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 13
        assert conn.execute("SELECT * FROM task_candidates ORDER BY id").fetchall() == dump
        assert conn.execute("SELECT COUNT(*) FROM task_cancellation_events").fetchone()[0] == 0
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")}
    finally:
        conn.close()
    assert {"task_cancellation_events_guard", "task_cancellation_freezes_task"} <= names
    assert harness.get("/v1/tasks", limit=200).json() == tasks_before
    assert harness.get("/v1/follow-ups").json() == follow_before
    assert _ok(harness, seeded["overdue_3"], "cancel", 0)["changed"] is True
    assert seeded["overdue_3"] not in _follow_up_ids(harness)
