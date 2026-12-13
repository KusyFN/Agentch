"""Per-segment transcript erasure (FR-07). Synthetic audio, text and archives only; no network."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from conftest import Harness, standard_wav, texts_script

from agentch import segment_erasure
from agentch.db import AUTOINCREMENT_TABLES, SCHEMA_VERSION, connect, init_db, transaction
from agentch.jobs import SEGMENT_ERASURE_HOLD_REASON
from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider

_SECRET = "秘密の予算案"
_TEXTS = [f"{_SECRET}を明日までに送ります。", "兄弟の雑談です"]
_START = "2026-11-30T10:00:00+09:00"
_NOTES = ("管理メモ", "レビューメモ", "完了メモ", "山田")
_SEG = "/v1/admin/recordings/{}/segments/{}/erasure"


def _transcribed(harness: Harness, texts_for: list[str], *, seed: int) -> str:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    recording_id = harness.upload_ok(standard_wav(seed=seed), recorded_at=_START)
    texts[recording_id] = texts_for
    harness.drain(worker)
    return recording_id


def _segment_ids(harness: Harness, recording_id: str) -> list[int]:
    segments = harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]
    return [s["citation"]["segment_id"] for s in segments]


def _preview(harness: Harness, rid: str, sid: int, scope: str = "admin", **body: Any) -> Any:
    return harness.client.post(
        _SEG.format(rid, sid) + "/preview", headers=harness.auth(scope),
        json={"recording_id": rid, "segment_id": sid, **body},
    )


def _token(harness: Harness, rid: str, sid: int) -> str:
    response = _preview(harness, rid, sid)
    assert response.status_code == 200, response.text
    return response.json()["preview_token"]


def _confirm(harness: Harness, rid: str, sid: int, token: str, scope: str = "admin", **extra: Any) -> Any:
    body = {"recording_id": rid, "segment_id": sid, "preview_token": token, "confirm": True, **extra}
    return harness.client.post(_SEG.format(rid, sid), headers=harness.auth(scope), json=body)


def _erase(harness: Harness, rid: str, sid: int) -> dict[str, Any]:
    response = _confirm(harness, rid, sid, _token(harness, rid, sid))
    assert response.status_code == 200, response.text
    return response.json()


def _rows(path: Path, sql: str, *params: object) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _db(harness: Harness) -> Path:
    return harness.settings.db_path


def _collect_segment_ids(value: Any) -> set[int]:
    found: set[int] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "segment_id" and isinstance(item, int):
                found.add(item)
            found |= _collect_segment_ids(item)
    elif isinstance(value, list):
        for item in value:
            found |= _collect_segment_ids(item)
    elif isinstance(value, str):
        found |= {int(m) for m in re.findall(r"/segments/(\d+)", value)}
    return found


def _seed(harness: Harness, rid: str) -> tuple[int, int, int]:
    """Target (with task) and sibling: corrections with notes, speakers A/B with names, reviewed task."""
    target, sibling = _segment_ids(harness, rid)
    admin = harness.auth("admin")
    base = f"/v1/admin/recordings/{rid}/segments"
    assert harness.client.post(f"{base}/{target}/corrections", headers=admin,
                               json={"text": f"{_SECRET}(訂正)", "note": "管理メモ"}).status_code == 200
    assert harness.client.post(f"{base}/{sibling}/corrections", headers=admin,
                               json={"text": "兄弟の訂正", "note": "兄弟メモ"}).status_code == 200
    for sid, label, name in ((target, "A", "山田"), (sibling, "B", "佐藤")):
        assert harness.client.put(f"{base}/{sid}/speaker", headers=admin, json={"label": label}).status_code == 200
        assert harness.client.put(f"/v1/admin/recordings/{rid}/speakers/{label}", headers=admin,
                                  json={"display_name": name}).status_code == 200
    (task,) = harness.get("/v1/tasks", recording_id=rid).json()["tasks"]
    assert _rows(_db(harness), "SELECT segment_id FROM task_candidates WHERE id = ?", task["task_id"]) == [(target,)]
    assert harness.client.patch(f"/v1/admin/tasks/{task['task_id']}", headers=admin, json={
        "review_state": "accepted", "note": "レビューメモ", "expected_revision_version": 1}).status_code == 200
    assert harness.client.put(f"/v1/admin/tasks/{task['task_id']}/completion", headers=admin,
                              json={"note": "完了メモ"}).status_code == 200
    return target, sibling, task["task_id"]


def _mcp_dump(harness: Harness, rid: str, target: int, sibling: int) -> str:
    server = McpServer(harness.client, harness.tokens["read"])
    search = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": "search_transcripts", "arguments": {"query": _SECRET}}})
    assert search["result"]["isError"] is False
    payload = json.loads(search["result"]["content"][0]["text"])
    assert payload["results"] == []
    # The request's own query is echoed back as normalized terms; everything else must be free of erased text.
    assert set(payload) == {"content_notice", "terms", "text_source", "results", "next_offset"}
    del payload["terms"]
    replies: list = [payload]
    for name, args in (
        ("get_transcript", {"recording_id": rid}),
        ("get_segment_context", {"recording_id": rid, "segment_id": sibling, "before": 3, "after": 3}),
        ("get_segment_context", {"recording_id": rid, "segment_id": target}),
        ("get_segment_revision", {"recording_id": rid, "segment_id": target, "version": 1}),
        ("list_task_candidates", {"recording_id": rid}), ("list_follow_ups", {}),
    ):
        replies.append(server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                              "params": {"name": name, "arguments": args}}))
    return json.dumps(replies, ensure_ascii=False)


def test_erases_only_the_target_segment_and_its_derivatives(harness: Harness) -> None:
    rid = _transcribed(harness, _TEXTS, seed=900)
    other = _transcribed(harness, ["別件の会話", "明後日までに確認します。"], seed=901)
    target, sibling, task_id = _seed(harness, rid)
    admin = harness.auth("admin")
    assert harness.client.post(f"/v1/admin/recordings/{rid}/clock-corrections", headers=admin, json={
        "start": "2026-11-29T10:00:00+09:00", "reason": "synthetic", "expected_revision": 0}).status_code == 200
    assert harness.client.post(f"/v1/admin/tasks/{task_id}/due-revalidation", headers=admin,
                               json={"expected_clock_revision": 1}).status_code == 200
    db = _db(harness)
    keep = {
        "sibling": ("SELECT * FROM segments WHERE id = ?", sibling),
        "sibling_revisions": ("SELECT * FROM segment_revisions WHERE segment_id = ?", sibling),
        "speaker_b": ("SELECT * FROM recording_speakers WHERE recording_id = ? AND label = 'B'", rid),
        "other_segments": ("SELECT * FROM segments WHERE recording_id = ?", other),
        "other_tasks": ("SELECT * FROM task_candidates WHERE recording_id = ?", other),
        "audio": ("SELECT * FROM audio_files WHERE 1 = ? OR 1 = 1 ORDER BY id", 1),
        "chunks": ("SELECT * FROM chunks WHERE 1 = ? OR 1 = 1 ORDER BY id", 1),
        "usage": ("SELECT * FROM usage_events WHERE 1 = ? OR 1 = 1 ORDER BY id", 1),
        "recordings": ("SELECT id, audio_expires_at_ms, content_sha256, status FROM recordings WHERE 1 = ? OR 1 = 1", 1),
        "jobs": ("SELECT * FROM jobs WHERE 1 = ? OR 1 = 1 ORDER BY id", 1),
        "clock": ("SELECT * FROM recording_clock_revisions WHERE 1 = ? OR 1 = 1", 1),
    }
    before = {k: _rows(db, sql, p) for k, (sql, p) in keep.items()}
    other_view = harness.get(f"/v1/recordings/{other}").json()

    preview = _preview(harness, rid, target).json()
    assert preview["would_erase"] == {"segments": 1, "segment_revisions": 1, "tasks": 1,
                                      "task_due_revalidations": 1, "speakers": 1}
    assert preview["preview_token"].startswith("tse_")
    assert all(s not in json.dumps(preview, ensure_ascii=False) for s in (_SECRET, *_NOTES))
    assert _token(harness, rid, target) == preview["preview_token"]  # stable while nothing changes
    result = _confirm(harness, rid, target, preview["preview_token"]).json()
    assert result["changed"] is True and result["erasure"]["segment_id"] == target
    assert all(s not in json.dumps(result, ensure_ascii=False) for s in (_SECRET, *_NOTES))

    assert {k: _rows(db, sql, p) for k, (sql, p) in keep.items()} == before
    for sql in ("SELECT COUNT(*) FROM segments WHERE id = ?", "SELECT COUNT(*) FROM segment_revisions WHERE segment_id = ?",
                "SELECT COUNT(*) FROM task_candidates WHERE segment_id = ?"):
        assert _rows(db, sql, target) == [(0,)]
    assert _rows(db, "SELECT COUNT(*) FROM task_due_revalidations") == [(0,)]
    assert _rows(db, "SELECT label FROM recording_speakers WHERE recording_id = ?", rid) == [("B",)]
    assert _rows(db, "PRAGMA foreign_key_check") == []
    tomb = _rows(db, "SELECT * FROM segment_erasures")
    assert len(tomb) == 1 and all(s not in repr(tomb) for s in (_SECRET, *_NOTES))
    columns = {r[1] for r in _rows(db, "PRAGMA table_info(segment_erasures)")}
    assert not columns & {"text", "text_norm", "note", "display_name"}

    # REST: segment, context, cited revision, search, tasks and follow-ups never reveal it.
    assert harness.get(f"/v1/recordings/{rid}/segments/{target}").status_code == 404
    assert harness.get(f"/v1/recordings/{rid}/segments/{target}/revisions/1").status_code == 404
    assert harness.get(f"/v1/admin/recordings/{rid}/segments/{target}/revisions", scope="admin").status_code == 404
    context = harness.get(f"/v1/recordings/{rid}/segments/{sibling}", before=3, after=3).json()
    assert context["context"]["before"] == [] and context["context"]["after"] == []
    for q in (_SECRET, "訂正", "山田"):
        for source in ("current", "original"):
            assert all(r["citation"]["segment_id"] != target for r in harness.search(q, text_source=source)["results"])
    assert harness.search(_SECRET, text_source="original")["results"] == []
    assert harness.search("兄弟の訂正")["results"][0]["citation"]["segment_id"] == sibling
    view = harness.get(f"/v1/recordings/{rid}").json()
    assert view["segments_erased_individually"] == 1 and view["segment_count"] == 1
    assert view["transcript_erasure"] is None
    dump = json.dumps([view, context, harness.get(f"/v1/recordings/{rid}/segments").json(),
                       harness.get("/v1/tasks").json(), harness.get("/v1/follow-ups").json(),
                       harness.get("/v1/recordings").json()], ensure_ascii=False)
    for secret in (_SECRET, *_NOTES):
        assert secret not in dump
    assert target not in _collect_segment_ids(json.loads(dump))
    mcp = _mcp_dump(harness, rid, target, sibling)
    for secret in (_SECRET, *_NOTES):
        assert secret not in mcp
    assert harness.get(f"/v1/recordings/{other}").json() == other_view


def test_admin_only_exact_ids_explicit_boolean_and_no_get(harness: Harness) -> None:
    rid = _transcribed(harness, _TEXTS, seed=910)
    other = _transcribed(harness, ["別件"], seed=911)
    target, sibling = _segment_ids(harness, rid)
    (other_segment,) = _segment_ids(harness, other)
    token = _token(harness, rid, target)
    for scope in ("read", "ingest"):
        assert _preview(harness, rid, target, scope=scope).status_code == 403
        assert _confirm(harness, rid, target, token, scope=scope).status_code == 403
    assert harness.get(_SEG.format(rid, target), scope="admin").status_code == 405
    assert harness.client.delete(_SEG.format(rid, target), headers=harness.auth("admin")).status_code == 405
    assert _preview(harness, rid, target, segment_id=sibling).status_code == 422
    assert _preview(harness, rid, target, recording_id=other).status_code == 422
    assert _preview(harness, rid, target, segment_id=str(target)).status_code == 422
    assert _confirm(harness, rid, target, token, segment_id=sibling).status_code == 422
    assert _confirm(harness, rid, target, token, confirm=False).status_code == 422
    assert _confirm(harness, rid, target, token, confirm="true").status_code == 422
    assert _confirm(harness, rid, target, token, confirm=1).status_code == 422
    assert _confirm(harness, rid, target, "tep_" + token[4:]).status_code == 422  # recording-wide token format
    assert _confirm(harness, rid, target, token, text=_SECRET).status_code == 422  # no extra fields
    # Wrong pairing: a segment of another recording is never selected (404), nor is a sibling's token valid.
    assert _preview(harness, rid, other_segment).status_code == 404
    assert _confirm(harness, other, target, token).status_code == 404
    assert _confirm(harness, rid, sibling, token).status_code == 409
    assert _preview(harness, rid, 999_999).status_code == 404
    assert _preview(harness, "rec_" + "0" * 32, target).status_code == 404
    assert _rows(_db(harness), "SELECT COUNT(*) FROM segments") == [(3,)]
    assert _rows(_db(harness), "SELECT COUNT(*) FROM segment_erasures") == [(0,)]


def test_stale_preview_note_only_and_concurrent_edits_fail_closed(harness: Harness) -> None:
    rid = _transcribed(harness, _TEXTS, seed=920)
    target, sibling, task_id = _seed(harness, rid)
    admin = harness.auth("admin")
    db = _db(harness)
    dump_sql = "SELECT COUNT(*) FROM segments WHERE id = ?"
    edits = (
        # Same-millisecond, note-only change of the target's task (completed_at is kept by COALESCE).
        lambda: harness.client.put(f"/v1/admin/tasks/{task_id}/completion", headers=admin, json={"note": "別メモ"}),
        # Same-millisecond rename of the sibling's speaker (not part of the target's rows at all).
        lambda: harness.client.put(f"/v1/admin/recordings/{rid}/speakers/B", headers=admin,
                                   json={"display_name": "別名"}),
        # A sibling correction.
        lambda: harness.client.post(f"/v1/admin/recordings/{rid}/segments/{sibling}/corrections", headers=admin,
                                    json={"text": "別の訂正"}),
    )
    for edit in edits:
        token = _token(harness, rid, target)
        assert edit().status_code == 200
        response = _confirm(harness, rid, target, token)
        assert response.status_code == 409 and "stale_preview" in response.text
        assert _rows(db, dump_sql, target) == [(1,)]

    # A concurrent writer on another connection between preview and confirm.
    token = _token(harness, rid, target)
    conn = connect(db)
    try:
        with transaction(conn):
            conn.execute("UPDATE segments SET speaker_label = NULL WHERE id = ?", (target,))
    finally:
        conn.close()
    assert _confirm(harness, rid, target, token).status_code == 409
    assert _rows(db, "SELECT COUNT(*) FROM segment_erasures") == [(0,)]
    assert _rows(db, "SELECT COUNT(*) FROM segment_revisions WHERE segment_id = ?", target) == [(1,)]
    # A fresh preview of the unchanged state erases; the earlier token can never become valid again.
    assert _confirm(harness, rid, target, _token(harness, rid, target)).status_code == 200


def test_retry_is_idempotent_and_never_deletes_another_row(harness: Harness) -> None:
    rid = _transcribed(harness, _TEXTS, seed=930)
    target, sibling, _ = _seed(harness, rid)
    token = _token(harness, rid, target)
    first = _confirm(harness, rid, target, token).json()
    db = _db(harness)
    tables = ("segments", "segment_revisions", "task_candidates", "recording_speakers", "segment_erasures")
    snapshot = {t: _rows(db, f"SELECT * FROM {t} ORDER BY rowid") for t in tables}
    again = _confirm(harness, rid, target, token)
    assert again.status_code == 200 and again.json() == {**first, "changed": False}
    assert _preview(harness, rid, target).json()["already_erased"] is True
    assert {t: _rows(db, f"SELECT * FROM {t} ORDER BY rowid") for t in tables} == snapshot
    # The sibling's speaker slot B survives (still used); the admin cannot resurrect the target.
    admin = harness.auth("admin")
    assert harness.client.post(f"/v1/admin/recordings/{rid}/segments/{target}/corrections", headers=admin,
                               json={"text": "x"}).status_code == 404
    assert harness.client.put(f"/v1/admin/recordings/{rid}/segments/{target}/speaker", headers=admin,
                              json={"label": "A"}).status_code == 404
    listing = harness.get(f"/v1/admin/recordings/{rid}/segment-erasures", scope="admin").json()
    assert [e["segment_id"] for e in listing["segment_erasures"]] == [target]
    assert harness.get(f"/v1/admin/recordings/{rid}/segment-erasures").status_code == 403


def test_speaker_slot_used_by_a_survivor_is_kept(harness: Harness) -> None:
    rid = _transcribed(harness, _TEXTS, seed=935)
    target, sibling = _segment_ids(harness, rid)
    admin = harness.auth("admin")
    for sid in (target, sibling):
        assert harness.client.put(f"/v1/admin/recordings/{rid}/segments/{sid}/speaker", headers=admin,
                                  json={"label": "A"}).status_code == 200
    assert harness.client.put(f"/v1/admin/recordings/{rid}/self-speaker", headers=admin,
                              json={"label": "A"}).status_code == 200
    before = _rows(_db(harness), "SELECT * FROM recording_speakers")
    offsets = _rows(_db(harness), "SELECT id, start_ms, end_ms, speaker_label FROM segments WHERE id = ?", sibling)
    assert _preview(harness, rid, target).json()["would_erase"]["speakers"] == 0
    _erase(harness, rid, target)
    assert _rows(_db(harness), "SELECT * FROM recording_speakers") == before
    assert _rows(_db(harness), "SELECT id, start_ms, end_ms, speaker_label FROM segments WHERE id = ?", sibling) == offsets


def test_ids_are_never_reused_across_recordings_worker_upload_and_reopen(harness: Harness) -> None:
    rid = _transcribed(harness, _TEXTS, seed=940)
    target, sibling = _segment_ids(harness, rid)
    (task,) = harness.get("/v1/tasks", recording_id=rid).json()["tasks"]
    _erase(harness, rid, target)  # holds the highest task id
    _erase(harness, rid, sibling)  # holds the highest segment id
    db = _db(harness)
    assert _rows(db, "SELECT MAX(id) FROM segments") == [(None,)]

    fresh = _transcribed(harness, ["資料を明日までに送ります。", "別の話"], seed=941)  # worker allocates normally
    new_ids = _segment_ids(harness, fresh)
    assert len(new_ids) == 2 and min(new_ids) > sibling
    (new_task,) = harness.get("/v1/tasks", recording_id=fresh).json()["tasks"]
    assert new_task["task_id"] > task["task_id"]
    for rec in (rid, fresh):
        for sid in (target, sibling):
            assert harness.get(f"/v1/recordings/{rec}/segments/{sid}").status_code == 404
    assert harness.client.patch(f"/v1/admin/tasks/{task['task_id']}", headers=harness.auth("admin"),
                                json={"review_state": "dismissed"}).status_code == 404

    init_db(db)  # reopen
    later = _transcribed(harness, ["さらに別の話"], seed=942)
    assert min(_segment_ids(harness, later)) > max(new_ids)

    conn = sqlite3.connect(db)
    try:
        chunk = conn.execute("SELECT id FROM chunks WHERE recording_id = ? LIMIT 1", (fresh,)).fetchone()[0]
        old_chunk = conn.execute("SELECT id FROM chunks WHERE recording_id = ? LIMIT 1", (rid,)).fetchone()[0]
        for sql, params in (
            ("INSERT INTO segments (id, recording_id, chunk_id, start_ms, end_ms, text, text_norm) "
             "VALUES (?, ?, ?, 0, 1, 'x', 'x')", (target, fresh, chunk)),
            ("INSERT INTO segments (recording_id, chunk_id, start_ms, end_ms, text, text_norm) "
             "VALUES (?, ?, 0, 1, 'x', 'x')", (rid, old_chunk)),  # the erased recording is never refilled
            ("INSERT INTO segment_revisions (segment_id, recording_id, version, action, text, text_norm, created_at_ms)"
             " VALUES (?, ?, 1, 'correct', 'x', 'x', 0)", (target, rid)),
            ("INSERT INTO task_candidates (recording_id, segment_id, text, kind, commitment, created_at_ms) "
             "VALUES (?, ?, 'x', 'commitment', 'explicit', 0)", (fresh, sibling)),
            ("UPDATE task_candidates SET segment_id = ? WHERE recording_id = ?", (target, fresh)),
            ("DELETE FROM segment_erasures WHERE segment_id = ?", (target,)),
            ("UPDATE segment_erasures SET recording_id = ? WHERE segment_id = ?", (fresh, target)),
        ):
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(sql, params)
    finally:
        conn.close()


def test_recording_wide_erasure_after_segment_erasure(harness: Harness) -> None:
    rid = _transcribed(harness, _TEXTS, seed=950)
    target, sibling, _ = _seed(harness, rid)
    token = _token(harness, rid, target)
    first = _confirm(harness, rid, target, token).json()
    wide = "/v1/admin/recordings/{}/transcript-erasure".format(rid)
    preview = harness.client.post(wide + "/preview", headers=harness.auth("admin"), json={"recording_id": rid}).json()
    assert preview["would_erase"] == {"segments": 1, "segment_revisions": 1, "tasks": 0,
                                      "task_due_revalidations": 0, "speakers": 1}
    response = harness.client.post(wide, headers=harness.auth("admin"), json={
        "recording_id": rid, "preview_token": preview["preview_token"], "confirm": True})
    assert response.status_code == 200, response.text
    db = _db(harness)
    assert _rows(db, "SELECT COUNT(*) FROM segments WHERE recording_id = ?", rid) == [(0,)]
    assert _rows(db, "SELECT segment_id FROM segment_erasures") == [(target,)]
    # A late retry of the segment confirm still returns its tombstone; a new segment preview is refused.
    retry = _confirm(harness, rid, target, token)
    assert retry.status_code == 200 and retry.json() == {**first, "changed": False}
    response = _preview(harness, rid, sibling)
    assert response.status_code == 409 and "transcript_already_erased" in response.text
    view = harness.get(f"/v1/recordings/{rid}").json()
    assert view["transcript_erasure"] is not None and view["segments_erased_individually"] == 1


def test_unready_and_inconsistent_rows_fail_closed(harness: Harness) -> None:
    queued = harness.upload_ok(standard_wav(seed=960))
    response = _preview(harness, queued, 1)
    assert response.status_code == 409 and "recording_not_erasable" in response.text
    rid = _transcribed(harness, _TEXTS, seed=961)
    other = _transcribed(harness, ["別件の会話"], seed=962)
    target, _ = _segment_ids(harness, rid)
    token = _token(harness, rid, target)
    db = _db(harness)
    conn = sqlite3.connect(db)
    try:  # synthetic legacy inconsistency: a task labelled `other` citing a segment of `rid`
        conn.execute("""INSERT INTO task_candidates (recording_id, segment_id, text, kind, commitment, created_at_ms)
                        VALUES (?, ?, '他の録音', 'commitment', 'explicit', 0)""", (other, target))
        conn.commit()
    finally:
        conn.close()
    tables = ("segments", "segment_revisions", "task_candidates", "recording_speakers", "transcript_mutations")
    dump = {t: _rows(db, f"SELECT * FROM {t} ORDER BY rowid") for t in tables}
    response = _preview(harness, rid, target)
    assert response.status_code == 409 and "inconsistent_transcript_links" in response.text
    assert _confirm(harness, rid, target, token).status_code == 409
    assert {t: _rows(db, f"SELECT * FROM {t} ORDER BY rowid") for t in tables} == dump

    # A failed (retryable) recording is refused like recording-wide erasure.
    done = _transcribed(harness, ["失敗扱い"], seed=963)
    (seg,) = _segment_ids(harness, done)
    token = _token(harness, done, seg)
    conn = sqlite3.connect(db)
    try:
        conn.execute("UPDATE jobs SET status = 'failed' WHERE recording_id = ?", (done,))
        conn.execute("UPDATE recordings SET status = 'failed' WHERE id = ?", (done,))
        conn.commit()
    finally:
        conn.close()
    response = _confirm(harness, done, seg, token)
    assert response.status_code == 409 and "recording_not_erasable" in response.text


def test_failure_mid_erasure_rolls_back_and_token_stays_valid(harness: Harness) -> None:
    rid = _transcribed(harness, _TEXTS, seed=965)
    target, _, _ = _seed(harness, rid)
    token = _token(harness, rid, target)
    db = _db(harness)
    tables = ("segments", "segment_revisions", "task_candidates", "recording_speakers", "segment_erasures")
    before = {t: _rows(db, f"SELECT * FROM {t} ORDER BY rowid") for t in tables}
    conn = sqlite3.connect(db)
    try:
        conn.execute("CREATE TRIGGER fault BEFORE INSERT ON segment_erasures BEGIN SELECT RAISE(ABORT, 'fault'); END")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(sqlite3.IntegrityError):
        _confirm(harness, rid, target, token)
    assert {t: _rows(db, f"SELECT * FROM {t} ORDER BY rowid") for t in tables} == before
    conn = sqlite3.connect(db)
    try:
        conn.execute("DROP TRIGGER fault")
        conn.commit()
    finally:
        conn.close()
    assert _confirm(harness, rid, target, token).status_code == 200


def test_reprocessing_a_recording_with_a_tombstone_is_refused(harness: Harness) -> None:
    rid = _transcribed(harness, _TEXTS, seed=970)
    target, _ = _segment_ids(harness, rid)
    _erase(harness, rid, target)
    db = _db(harness)
    conn = sqlite3.connect(db)
    try:  # a hypothetical future reprocessing path that requeues the recording
        conn.execute("UPDATE chunks SET status = 'pending' WHERE recording_id = ?", (rid,))
        conn.execute("UPDATE jobs SET status = 'queued', next_attempt_at_ms = 0 WHERE recording_id = ?", (rid,))
        conn.execute("UPDATE recordings SET status = 'queued' WHERE id = ?", (rid,))
        conn.commit()
    finally:
        conn.close()
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script({rid: _TEXTS})))
    harness.drain(worker)
    job = harness.job_for(rid)
    assert job["status"] == "failed" and job["last_error"] == SEGMENT_ERASURE_HOLD_REASON
    assert harness.search(_SECRET)["results"] == []
    response = harness.client.post(f"/v1/admin/jobs/{job['job_id']}/retry", headers=harness.auth("admin"))
    assert response.status_code == 409 and "segment_erasure_hold" in response.text
    # The worker is not stuck: a new upload is processed normally.
    fresh = _transcribed(harness, ["新しい話"], seed=971)
    assert len(_segment_ids(harness, fresh)) == 1


def _downgrade_to_v9(db: Path) -> None:
    """Rebuilds a synthetic schema 9 archive: plain INTEGER PRIMARY KEY ids, no tombstone table."""
    conn = sqlite3.connect(db)
    try:
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall():
            conn.execute(f'DROP TRIGGER "{name}"')
        for table in AUTOINCREMENT_TABLES:
            sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (table,)).fetchone()[0]
            sql = re.sub(r"^CREATE TABLE (IF NOT EXISTS )?\"?\w+\"? \(", f"CREATE TABLE {table}_v9 (",
                         sql.replace(" AUTOINCREMENT", ""))
            assert sql.startswith(f"CREATE TABLE {table}_v9 (")
            conn.execute(sql)
            conn.execute(f"INSERT INTO {table}_v9 SELECT * FROM {table}")
            conn.execute(f"DROP TABLE {table}")
            conn.execute(f"ALTER TABLE {table}_v9 RENAME TO {table}")
        conn.execute("DROP TABLE segment_erasures")
        assert conn.execute("SELECT COUNT(*) FROM task_cancellation_events").fetchone()[0] == 0
        conn.execute("DROP TABLE task_cancellation_events")  # schema 12; its triggers were dropped above
        assert conn.execute("SELECT COUNT(*) FROM follow_up_ledger").fetchone()[0] == 0
        conn.execute("DROP TABLE follow_up_ledger")  # schema 13; likewise
        assert conn.execute("SELECT COUNT(*) FROM transcript_comparisons").fetchone()[0] == 0
        conn.execute("DROP TABLE transcript_comparisons")  # schema 14; likewise
        assert conn.execute("SELECT COUNT(*) FROM auday_async_tasks").fetchone()[0] == 0
        conn.execute("DROP TABLE auday_async_tasks")  # schema 15; likewise
        assert conn.execute("SELECT COUNT(*) FROM segment_chunk_speakers").fetchone()[0] == 0
        conn.execute("DROP TABLE segment_chunk_speakers")  # schema 16; likewise
        conn.execute("DELETE FROM sqlite_sequence")
        conn.execute("UPDATE schema_meta SET version = 9")
        conn.commit()
    finally:
        conn.close()


def test_populated_version_9_archive_upgrades_unchanged_then_never_reuses_ids(harness: Harness) -> None:
    rid = _transcribed(harness, _TEXTS, seed=980)
    other = _transcribed(harness, ["別件の会話"], seed=981)
    target, sibling, task_id = _seed(harness, rid)
    admin = harness.auth("admin")
    assert harness.client.post(f"/v1/admin/recordings/{rid}/clock-corrections", headers=admin, json={
        "start": "2026-11-29T10:00:00+09:00", "reason": "synthetic", "expected_revision": 0}).status_code == 200
    assert harness.client.post(f"/v1/admin/tasks/{task_id}/due-revalidation", headers=admin,
                               json={"expected_clock_revision": 1}).status_code == 200
    # An earlier recording-wide erasure in the v9 archive (version/audit references kept elsewhere).
    erased = _transcribed(harness, ["消された会話"], seed=982)
    wide = f"/v1/admin/recordings/{erased}/transcript-erasure"
    token = harness.client.post(wide + "/preview", headers=admin, json={"recording_id": erased}).json()["preview_token"]
    assert harness.client.post(wide, headers=admin, json={
        "recording_id": erased, "preview_token": token, "confirm": True}).status_code == 200
    db = _db(harness)
    views = {r: harness.get(f"/v1/recordings/{r}").json() for r in (rid, other, erased)}
    revision = harness.get(f"/v1/recordings/{rid}/segments/{sibling}/revisions/1").json()
    _downgrade_to_v9(db)
    audited = ("recordings", "segments", "segment_revisions", "task_candidates", "task_due_revalidations",
               "recording_speakers", "audio_files", "chunks", "jobs", "usage_events", "transcript_erasures",
               "transcript_mutations", "recording_clock_revisions")
    dump = {t: _rows(db, f"SELECT * FROM {t} ORDER BY rowid") for t in audited}
    assert "AUTOINCREMENT" not in _rows(db, "SELECT sql FROM sqlite_master WHERE name = 'segments'")[0][0]

    init_db(db)

    assert _rows(db, "SELECT version FROM schema_meta") == [(SCHEMA_VERSION,)] and SCHEMA_VERSION == 20
    assert {t: _rows(db, f"SELECT * FROM {t} ORDER BY rowid") for t in audited} == dump
    for table in AUTOINCREMENT_TABLES:
        assert "AUTOINCREMENT" in _rows(db, "SELECT sql FROM sqlite_master WHERE name = ?", table)[0][0]
    seq = dict(_rows(db, "SELECT name, seq FROM sqlite_sequence"))
    assert seq["segments"] == _rows(db, "SELECT MAX(id) FROM segments")[0][0]
    assert _rows(db, "SELECT COUNT(*) FROM segment_erasures") == [(0,)]
    assert _rows(db, "PRAGMA foreign_key_check") == []
    for recording_id, view in views.items():
        assert harness.get(f"/v1/recordings/{recording_id}").json() == view
    assert harness.get(f"/v1/recordings/{rid}/segments/{sibling}/revisions/1").json() == revision
    init_db(db)  # idempotent reopen

    # After the upgrade, erasing the highest segment id never lets a new upload reuse it.
    (last,) = _segment_ids(harness, other)
    assert last == _rows(db, "SELECT MAX(id) FROM segments")[0][0]
    _erase(harness, other, last)
    _erase(harness, rid, target)
    fresh = _transcribed(harness, ["新しい会話"], seed=983)
    assert min(_segment_ids(harness, fresh)) > last
    assert harness.get(f"/v1/recordings/{rid}/segments/{sibling}/revisions/1").json() == revision
    assert harness.get(f"/v1/recordings/{rid}/segments/{target}/revisions/1").status_code == 404


def test_version_9_upgrade_keeps_every_trigger_index_and_view_in_the_same_transaction(harness: Harness) -> None:
    from agentch.db import _migrate_existing

    rid = _transcribed(harness, _TEXTS, seed=985)
    db = _db(harness)
    app_guard = _rows(db, "SELECT sql FROM sqlite_master WHERE name = 'segments_source_immutable'")[0][0]
    _downgrade_to_v9(db)
    custom = {
        ("trigger", "segments_source_immutable"): app_guard,
        ("trigger", "custom_segments_audit"): "CREATE TRIGGER custom_segments_audit BEFORE DELETE ON segments "
                                              "WHEN OLD.id < 0 BEGIN SELECT RAISE(ABORT, 'custom'); END",
        ("index", "custom_segments_end"): "CREATE INDEX custom_segments_end ON segments(end_ms)",
        ("view", "custom_segment_ids"): "CREATE VIEW custom_segment_ids AS SELECT id, recording_id FROM segments",
    }
    conn = sqlite3.connect(db)
    try:
        for sql in custom.values():
            conn.execute(sql)
        conn.commit()
    finally:
        conn.close()
    before = _rows(db, "SELECT * FROM segments ORDER BY id")

    conn = connect(db)
    try:
        _migrate_existing(conn)  # SCHEMA has not run yet: everything must already be back
        present = {(r[0], r[1]): r[2] for r in conn.execute("SELECT type, name, sql FROM sqlite_master")}
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 20
    finally:
        conn.close()
    for key, sql in custom.items():
        assert present.get(key) == sql, key
    assert "AUTOINCREMENT" in present[("table", "segments")]
    assert _rows(db, "SELECT * FROM segments ORDER BY id") == before
    with pytest.raises(sqlite3.IntegrityError):
        conn = connect(db)
        try:
            conn.execute("UPDATE segments SET text = 'x' WHERE recording_id = ?", (rid,))
        finally:
            conn.close()
    init_db(db)
    assert {k for k in custom} <= {(r[0], r[1]) for r in _rows(db, "SELECT type, name FROM sqlite_master")}


def _backup(db: Path, dest: Path) -> None:
    src, out = sqlite3.connect(db), sqlite3.connect(dest)
    try:
        src.backup(out)
    finally:
        src.close()
        out.close()


def _apply(path: Path, doc: Any) -> dict[str, Any]:
    conn = connect(path)
    try:
        with transaction(conn):
            return segment_erasure.apply_manifest(conn, doc, now_ms=1)
    finally:
        conn.close()


def test_erasure_manifest_reapplies_to_a_pre_erasure_backup_without_guessing(harness: Harness, tmp_path: Path) -> None:
    rid = _transcribed(harness, _TEXTS, seed=990)
    wide_rid = _transcribed(harness, [f"{_SECRET}の全体"], seed=991)
    target, sibling, _ = _seed(harness, rid)
    pending = harness.upload_ok(standard_wav(seed=992), recorded_at=_START)  # queued in the backup
    db = _db(harness)
    backup = tmp_path / "backup.sqlite3"
    _backup(db, backup)

    harness.drain(harness.make_worker(FakeTranscriptionProvider(script=texts_script({pending: [_SECRET, "後"]}))))
    pending_first = _segment_ids(harness, pending)[0]
    first = _erase(harness, rid, target)
    _erase(harness, pending, pending_first)
    admin = harness.auth("admin")
    wide = f"/v1/admin/recordings/{wide_rid}/transcript-erasure"
    token = harness.client.post(wide + "/preview", headers=admin, json={"recording_id": wide_rid}).json()["preview_token"]
    assert harness.client.post(wide, headers=admin, json={
        "recording_id": wide_rid, "preview_token": token, "confirm": True}).status_code == 200

    conn = connect(db)
    try:
        doc = segment_erasure.export_manifest(conn)
    finally:
        conn.close()
    text = json.dumps(doc, ensure_ascii=False)
    for secret in (_SECRET, *_NOTES, "佐藤"):
        assert secret not in text
    assert {s["segment_id"] for s in doc["segments"]} == {target, pending_first}
    assert [r["recording_id"] for r in doc["recordings"]] == [wide_rid]

    # A mismatching identity (offsets differ) is refused as a whole: nothing changes, nothing is guessed.
    mismatch = tmp_path / "mismatch.sqlite3"
    shutil.copy(backup, mismatch)
    init_db(mismatch)
    conn = sqlite3.connect(mismatch)
    try:
        conn.execute("DROP TRIGGER segments_source_immutable")
        conn.execute("UPDATE segments SET start_ms = start_ms + 1 WHERE id = ?", (target,))
        conn.commit()
        before = {t: conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()
                  for t in ("segments", "segment_erasures", "transcript_erasures", "sqlite_sequence")}
    finally:
        conn.close()
    with pytest.raises(segment_erasure.ManifestError) as excinfo:
        _apply(mismatch, doc)
    assert {"recording_id": rid, "segment_id": target, "problem": "segment_identity_mismatch"} in excinfo.value.problems
    assert {t: _rows(mismatch, f"SELECT * FROM {t} ORDER BY rowid") for t in before} == before

    # Unsupported version and smuggled fields are refused before anything is read.
    for bad in ({**doc, "version": 2}, {**doc, "segments": [{**doc["segments"][0], "text": "x"}]}, {"format": "x"}):
        with pytest.raises(segment_erasure.ManifestError):
            _apply(backup, bad)

    restored = tmp_path / "restored.sqlite3"
    shutil.copy(backup, restored)
    init_db(restored)
    assert _rows(restored, "SELECT COUNT(*) FROM segments WHERE id = ?", target) == [(1,)]
    report = _apply(restored, doc)
    assert report["segments_erased"] == [{"recording_id": rid, "segment_id": target}]
    assert report["segments_reserved"] == [{"recording_id": pending, "segment_id": pending_first}]
    assert report["recordings_erased"] == [wide_rid]
    assert _rows(restored, "SELECT erasure_id, origin FROM segment_erasures WHERE segment_id = ?", target) == [
        (first["erasure"]["erasure_id"], "admin_api")]
    for table, column in (("segments", "text"), ("segment_revisions", "text"), ("task_candidates", "text"),
                          ("segment_revisions", "note"), ("task_candidates", "review_note"),
                          ("recording_speakers", "display_name")):
        hits = _rows(restored, f"SELECT COUNT(*) FROM {table} WHERE {column} LIKE ? OR {column} IN (?, ?, ?, ?)",
                     f"%{_SECRET}%", *_NOTES)
        assert hits == [(0,)], (table, column)
    assert _rows(restored, "SELECT COUNT(*) FROM segments WHERE id = ?", sibling) == [(1,)]
    live_seq = dict(_rows(db, "SELECT name, seq FROM sqlite_sequence"))
    restored_seq = dict(_rows(restored, "SELECT name, seq FROM sqlite_sequence"))
    for table in AUTOINCREMENT_TABLES:
        assert restored_seq.get(table, 0) >= live_seq.get(table, 0), table
    assert _rows(restored, "PRAGMA foreign_key_check") == []
    exported_again = connect(restored)
    try:
        # Reservations from a pre-transcription restore are erasure rules too and must
        # survive an export for the next restore.
        assert segment_erasure.export_manifest(exported_again)["segments"] == doc["segments"]
    finally:
        exported_again.close()
    # Applying again changes nothing.
    again = _apply(restored, doc)
    assert again["segments_erased"] == [] and again["recordings_erased"] == []
    assert len(again["segments_already_erased"]) == 2 and again["recordings_already_erased"] == [wide_rid]

    # A database that already allocated a manifest segment id, yet has neither the row nor an
    # erasure for it, is not this manifest's lineage: refused, nothing reserved.
    foreign = tmp_path / "foreign.sqlite3"
    _backup(db, foreign)
    conn = sqlite3.connect(foreign)
    try:
        conn.execute("DROP TRIGGER segment_erasures_no_delete")
        conn.execute("DELETE FROM segment_erasures WHERE segment_id = ?", (pending_first,))
        conn.commit()
        before = conn.execute("SELECT * FROM segment_erasures ORDER BY rowid").fetchall()
    finally:
        conn.close()
    with pytest.raises(segment_erasure.ManifestError) as excinfo:
        _apply(foreign, {**doc, "recordings": []})
    assert {"recording_id": pending, "segment_id": pending_first,
            "problem": "segment_id_allocated_here_but_missing"} in excinfo.value.problems
    assert _rows(foreign, "SELECT * FROM segment_erasures ORDER BY rowid") == before

    # Duplicates, out-of-range integers, inverted offsets and non-string ids are refused up front.
    seg = doc["segments"][0]
    for bad in (
        {**doc, "segments": [seg, {**seg, "erasure_id": "ser_" + "0" * 32}]},
        {**doc, "segments": [seg, {**seg, "segment_id": seg["segment_id"] + 10**6}]},
        {**doc, "segments": [{**seg, "segment_id": 2**63}]},
        {**doc, "segments": [{**seg, "start_ms": seg["end_ms"] + 1}]},
        {**doc, "segments": [{**seg, "recording_id": [seg["recording_id"]]}]},
        {**doc, "id_floors": {"segments": 2**64}},
        {**doc, "extra": 1},
    ):
        with pytest.raises(segment_erasure.ManifestError):
            _apply(restored, bad)


def test_manifest_apply_cli_is_a_dry_run_unless_confirmed() -> None:
    from agentch.cli import _build_parser

    parser = _build_parser()
    assert parser.parse_args(["erasure-manifest", "apply", "m.json"]).confirm_to_apply is False
    assert parser.parse_args(["erasure-manifest", "apply", "m.json", "--confirm-to-apply"]).confirm_to_apply is True
    with pytest.raises(SystemExit):
        parser.parse_args(["erasure-manifest", "apply", "m.json", "--dry-run", "--confirm-to-apply"])
