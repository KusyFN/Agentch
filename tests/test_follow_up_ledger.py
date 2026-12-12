"""Local follow-up dedupe ledger (FR-06.6 first slice, schema 13). Synthetic data only; no network.

Nothing here sends, schedules or delivers anything: staging only records an admin decision locally.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import date
from typing import Any

import pytest
from conftest import Harness, drop_schema_13_objects
from fastapi.testclient import TestClient
from test_follow_ups import seeded  # noqa: F401  (fixture)

from agentch import follow_up_ledger, queries
from agentch.api import create_app
from agentch.db import LEDGER_SCHEMA, SCHEMA_VERSION, connect, init_db, read_snapshot, transaction
from agentch.follow_up_evidence import evidence_key

_ENTRY_ID = re.compile(r"^ful_[0-9a-f]{32}$")
_WIDE = {"overdue_days": 30, "due_within_days": 30}


def _follow_up(harness: Harness, task_id: int) -> dict[str, Any]:
    items = harness.get("/v1/follow-ups", **_WIDE).json()["follow_ups"]
    return next(i for i in items if i["task_id"] == task_id)


def _current_evidence(harness: Harness, task_id: int) -> str:
    """The task's evidence key as of now (also for tasks polling does not list, e.g. dismissed ones)."""
    conn = connect(harness.settings.db_path)
    try:
        task = queries.get_task(conn, task_id)
        return evidence_key(task) if task is not None else "fev_" + "0" * 64
    finally:
        conn.close()


def _stage(harness: Harness, task_id: int, change_key: str, segment_id: Any, *, scope: str = "admin",
           evidence: str | None = None, **extra: Any) -> Any:
    """Stages with the given keys; evidence defaults to the task's *current* evidence key so tests of the
    other gates are not masked by staleness. ABA tests pass an old poll's evidence explicitly."""
    if evidence is None:
        evidence = _current_evidence(harness, task_id)
    return harness.client.post(f"/v1/admin/tasks/{task_id}/follow-up-ledger", headers=harness.auth(scope),
                               json={"change_key": change_key, "evidence_key": evidence,
                                     "segment_id": segment_id, **extra})


def _stage_item(harness: Harness, item: dict[str, Any], **extra: Any) -> Any:
    """Stages exactly what one poll returned (change_key, evidence_key, segment_id)."""
    return _stage(harness, item["task_id"], item["change_key"], item["source"]["segment_id"],
                  evidence=item["evidence_key"], **extra)


def _stage_ok(harness: Harness, task_id: int, **extra: Any) -> dict[str, Any]:
    item = _follow_up(harness, task_id)
    response = _stage_item(harness, item, **extra)
    assert response.status_code == 200, response.text
    return response.json()


def _refused(response: Any) -> tuple[int, str, str | None]:
    detail = response.json()["detail"]
    return response.status_code, detail["code"], detail.get("reason")


def _entry(harness: Harness, entry_id: str) -> dict[str, Any]:
    response = harness.get(f"/v1/admin/follow-up-ledger/{entry_id}", scope="admin")
    assert response.status_code == 200, response.text
    return response.json()


def _status(harness: Harness, entry_id: str) -> tuple[str, str | None]:
    entry = _entry(harness, entry_id)
    return entry["status"], entry["status_reason"]


def _count(harness: Harness) -> int:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM follow_up_ledger").fetchone()[0]
    finally:
        conn.close()


def _admin(harness: Harness, method: str, path: str, **kwargs: Any) -> Any:
    response = harness.client.request(method, path, headers=harness.auth("admin"), **kwargs)
    assert response.status_code == 200, response.text
    return response.json()


def _accept(harness: Harness, task_id: int, state: str = "accepted", expected: int | None = None) -> None:
    body: dict[str, Any] = {"review_state": state}
    if expected is not None:
        body["expected_revision_version"] = expected
    _admin(harness, "PATCH", f"/v1/admin/tasks/{task_id}", json=body)


def test_stage_dedupes_across_connections_and_apps_and_polling_stays_read_only(
    harness: Harness, seeded: dict
) -> None:
    task_id = seeded["upcoming_accepted"]
    polling_before = harness.get("/v1/follow-ups").json()

    first = _stage_ok(harness, task_id)
    assert first["changed"] is True and _ENTRY_ID.match(first["entry_id"])
    assert (first["status"], first["status_reason"], first["delivery"]) == ("staged", None, "not_implemented")
    assert first["change_key"] == f"task-{task_id}:2026-12-05:accepted"
    assert first["staged"] == {"at": "2026-12-01T03:00:00.000Z", "local_date": "2026-12-01",
                               "overdue_days": 7, "due_within_days": 7}
    assert first["evidence_key"].startswith("fev_") and len(first["evidence_key"]) == 68
    # No task text, notes, names or token in the entry.
    assert "upcoming_accepted" not in json.dumps(first) and harness.tokens["admin"] not in json.dumps(first)

    again = _stage_ok(harness, task_id)
    assert again["changed"] is False and again["entry_id"] == first["entry_id"]

    # A separate app instance (fresh connections) and a direct module call see the same entry.
    with TestClient(create_app(harness.settings, clock=harness.clock)) as other:
        response = other.post(f"/v1/admin/tasks/{task_id}/follow-up-ledger", headers=harness.auth("admin"),
                              json={"change_key": first["change_key"], "evidence_key": first["evidence_key"],
                                    "segment_id": first["source"]["segment_id"]})
    assert response.status_code == 200 and response.json()["entry_id"] == first["entry_id"]
    conn = connect(harness.settings.db_path)
    try:
        with transaction(conn):
            outcome = follow_up_ledger.stage(
                conn, task_id, change_key=first["change_key"], evidence_key=first["evidence_key"],
                segment_id=first["source"]["segment_id"],
                today=date(2026, 12, 1), overdue_days=7, due_within_days=7, now_ms=1, token_id=None,
            )
    finally:
        conn.close()
    assert outcome.changed is False and outcome.entry["entry_id"] == first["entry_id"]

    # Still the same entry on a later local day while the evidence is unchanged.
    harness.clock.advance(days=1)
    assert _stage_ok(harness, task_id)["entry_id"] == first["entry_id"]
    assert _count(harness) == 1
    harness.clock.advance(days=-1)
    assert harness.get("/v1/follow-ups").json() == polling_before


def test_endpoints_require_admin_scope(harness: Harness, seeded: dict) -> None:
    task_id = seeded["upcoming_accepted"]
    item = _follow_up(harness, task_id)
    for scope in ("read", "ingest"):
        assert _stage(harness, task_id, item["change_key"], item["source"]["segment_id"], scope=scope).status_code == 403
        assert harness.get("/v1/admin/follow-up-ledger", scope=scope).status_code == 403
        assert harness.get(f"/v1/admin/follow-up-ledger/ful_{'0' * 32}", scope=scope).status_code == 403
    assert harness.client.post(f"/v1/admin/tasks/{task_id}/follow-up-ledger",
                               json={"change_key": item["change_key"], "evidence_key": item["evidence_key"],
                                     "segment_id": 1}).status_code == 401
    assert harness.client.get("/v1/admin/follow-up-ledger").status_code == 401
    assert _count(harness) == 0
    entry_id = _stage_ok(harness, task_id)["entry_id"]
    assert harness.get(f"/v1/admin/follow-up-ledger/{entry_id}", scope="read").status_code == 403
    assert harness.get(f"/v1/admin/follow-up-ledger/ful_{'0' * 32}", scope="admin").status_code == 404
    assert harness.get("/v1/admin/follow-up-ledger/not-an-id", scope="admin").status_code == 422


def test_stale_keys_pending_and_ineligible_tasks_are_refused(harness: Harness, seeded: dict) -> None:
    pending = _follow_up(harness, seeded["overdue_3"])
    assert _refused(_stage(harness, seeded["overdue_3"], pending["change_key"], pending["source"]["segment_id"])) == (
        409, "task_not_accepted", None)

    # A key returned before the review changed is stale; so is a wrong source or another task's key.
    _accept(harness, seeded["overdue_3"])
    sid = pending["source"]["segment_id"]
    assert _refused(_stage(harness, seeded["overdue_3"], pending["change_key"], sid))[:2] == (409, "stale_follow_up_key")
    current = _follow_up(harness, seeded["overdue_3"])["change_key"]
    assert _refused(_stage(harness, seeded["overdue_3"], current, sid + 1))[:2] == (409, "stale_follow_up_key")
    assert _refused(_stage(harness, seeded["upcoming_accepted"], current, sid))[:2] == (409, "stale_follow_up_key")
    assert _count(harness) == 0
    assert _stage(harness, seeded["overdue_3"], current, sid).status_code == 200

    dismissed_key = f"task-{seeded['dismissed']}:2026-12-02:dismissed"
    assert _refused(_stage(harness, seeded["dismissed"], dismissed_key, sid))[:2] == (409, "task_not_accepted")

    # Same gates as polling: a guessed year or a date outside the requested window is not staged.
    _accept(harness, seeded["year_inferred"])
    key = f"task-{seeded['year_inferred']}:2026-12-03:accepted"
    assert _refused(_stage(harness, seeded["year_inferred"], key, sid)) == (
        409, "follow_up_not_eligible", "untrusted_due_date")
    _accept(harness, seeded["far_future"])
    key = f"task-{seeded['far_future']}:2026-12-20:accepted"
    assert _refused(_stage(harness, seeded["far_future"], key, sid)) == (409, "follow_up_not_eligible", "outside_window")
    assert _stage(harness, seeded["far_future"], key, sid, due_within_days=30).status_code == 200

    assert _refused(_stage(harness, 999999, "task-999999:2026-12-01:accepted", sid))[:2] == (404, "task_not_found")
    for bad in ({"extra": 1}, {"due_within_days": 31}, {"overdue_days": -1}, {"evidence_key": "fev_short"},
                {"evidence_key": None}):
        assert _stage(harness, seeded["far_future"], key, sid, **bad).status_code == 422
    for bogus in (True, str(sid), float(sid)):
        assert _stage(harness, seeded["far_future"], key, bogus).status_code == 422
    assert _count(harness) == 2


def test_completion_cancellation_review_and_correction_suppress_terminally(harness: Harness, seeded: dict) -> None:
    task_id = seeded["upcoming_accepted"]
    path = f"/v1/admin/tasks/{task_id}"
    staged = _stage_ok(harness, task_id)
    a = staged["entry_id"]

    _admin(harness, "PUT", f"{path}/completion", json={})
    assert _status(harness, a) == ("suppressed", "completed")
    assert _refused(_stage(harness, task_id, staged["change_key"], staged["source"]["segment_id"])) == (
        409, "follow_up_not_eligible", "completed")
    _admin(harness, "DELETE", f"{path}/completion")
    assert _status(harness, a) == ("suppressed", "completed")  # reopen never reactivates it
    b = _stage_ok(harness, task_id)
    assert b["changed"] is True and b["entry_id"] != a

    _admin(harness, "POST", f"{path}/cancel", json={"expected_revision": 0})
    assert _status(harness, b["entry_id"]) == ("suppressed", "canceled")
    assert _refused(_stage(harness, task_id, b["change_key"], b["source"]["segment_id"])) == (
        409, "follow_up_not_eligible", "canceled")
    _admin(harness, "POST", f"{path}/restore", json={"expected_revision": 1})
    assert _status(harness, b["entry_id"]) == ("suppressed", "canceled")  # restore never reactivates it
    c = _stage_ok(harness, task_id)["entry_id"]
    assert c not in (a, b["entry_id"])

    _accept(harness, task_id, "pending")
    _accept(harness, task_id, "accepted")
    assert _status(harness, c) == ("suppressed", "review_changed")
    d = _stage_ok(harness, task_id)

    rid, sid = d["source"]["recording_id"], d["source"]["segment_id"]
    _admin(harness, "POST", f"/v1/admin/recordings/{rid}/segments/{sid}/corrections",
           json={"text": "訂正文", "expected_version": 0})
    assert _status(harness, d["entry_id"]) == ("suppressed", "transcript_revised")
    assert _refused(_stage(harness, task_id, d["change_key"], sid)) == (409, "follow_up_not_eligible", "needs_recheck")
    _accept(harness, task_id, "accepted", expected=1)  # reviewed, but the correction is still in force
    assert _refused(_stage(harness, task_id, d["change_key"], sid))[2] == "correction_in_force"
    _admin(harness, "DELETE", f"/v1/admin/recordings/{rid}/segments/{sid}/correction")
    assert _refused(_stage(harness, task_id, d["change_key"], sid))[2] == "needs_recheck"
    _accept(harness, task_id, "accepted", expected=2)  # explicit review against the cleared revision
    e = _stage_ok(harness, task_id)
    assert e["basis"]["source_revision_version"] == 2 and e["status"] == "staged"

    # Bounded, paged admin read; every entry is rechecked; exactly one entry is active.
    first = harness.get("/v1/admin/follow-up-ledger", scope="admin", task_id=task_id, limit=2).json()
    walked, cursor = list(first["entries"]), first["next_cursor"]
    while cursor is not None:
        page = harness.get("/v1/admin/follow-up-ledger", scope="admin", task_id=task_id, limit=2, cursor=cursor).json()
        assert len(page["entries"]) <= 2
        walked += page["entries"]
        cursor = page["next_cursor"]
    assert [(x["entry_id"], x["status"], x["status_reason"]) for x in walked] == [
        (a, "suppressed", "completed"), (b["entry_id"], "suppressed", "canceled"), (c, "suppressed", "review_changed"),
        (d["entry_id"], "suppressed", "transcript_revised"), (e["entry_id"], "staged", None)]
    assert harness.get("/v1/admin/follow-up-ledger", scope="admin", limit=101).status_code == 422
    assert harness.get("/v1/admin/follow-up-ledger", scope="admin", cursor="1; DROP").status_code == 422


def test_due_clock_correction_suppresses_only_clock_dependent_entries(harness: Harness, seeded: dict) -> None:
    relative, explicit = seeded["extracted"], seeded["upcoming_accepted"]
    _accept(harness, relative)
    x, y = _stage_ok(harness, relative), _stage_ok(harness, explicit)
    rid = x["source"]["recording_id"]
    _admin(harness, "POST", f"/v1/admin/recordings/{rid}/clock-corrections",
           json={"start": "2026-11-29T10:00:00+09:00", "reason": "synthetic", "expected_revision": 0})
    assert _status(harness, x["entry_id"]) == ("suppressed", "recording_clock_corrected")
    assert _status(harness, y["entry_id"]) == ("staged", None)
    assert _refused(_stage(harness, relative, x["change_key"], x["source"]["segment_id"])) == (
        409, "follow_up_not_eligible", "due_needs_revalidation")


def test_relevance_expires_with_time_and_restaging_needs_a_valid_window(harness: Harness, seeded: dict) -> None:
    task_id = seeded["upcoming_accepted"]  # due 2026-12-05
    first = _stage_ok(harness, task_id, overdue_days=0)
    harness.clock.advance(days=4)  # 2026-12-05 in Tokyo: still due today
    assert _status(harness, first["entry_id"]) == ("staged", None)
    harness.clock.advance(days=1)  # 2026-12-06
    assert _status(harness, first["entry_id"]) == ("expired", "expired")
    assert _refused(_stage(harness, task_id, first["change_key"], first["source"]["segment_id"], overdue_days=0)) == (
        409, "follow_up_not_eligible", "outside_window")
    second = _stage_ok(harness, task_id, overdue_days=1)
    assert second["changed"] is True and second["entry_id"] != first["entry_id"]
    assert _status(harness, first["entry_id"]) == ("suppressed", "expired")
    harness.clock.advance(days=1)  # 2026-12-07
    assert _status(harness, second["entry_id"]) == ("expired", "expired")


def test_read_recheck_fails_closed_when_evidence_changed_behind_the_triggers(harness: Harness, seeded: dict) -> None:
    task_id = seeded["upcoming_accepted"]
    entry = _stage_ok(harness, task_id)
    conn = connect(harness.settings.db_path)
    try:
        conn.execute("DROP TRIGGER follow_up_ledger_on_task_change")  # simulate a writer the triggers missed
        conn.execute("UPDATE task_candidates SET due_date = '2026-12-04' WHERE id = ?", (task_id,))
        conn.executescript(LEDGER_SCHEMA)
    finally:
        conn.close()
    assert _status(harness, entry["entry_id"]) == ("stale", "evidence_changed")
    fresh = _stage_ok(harness, task_id)
    assert fresh["entry_id"] != entry["entry_id"]
    assert _status(harness, entry["entry_id"]) == ("suppressed", "evidence_changed")


def test_database_guards(harness: Harness, seeded: dict) -> None:
    entry = _stage_ok(harness, seeded["upcoming_accepted"])
    conn = connect(harness.settings.db_path)
    try:
        row = conn.execute("SELECT * FROM follow_up_ledger").fetchone()
        columns = [k for k in row.keys() if k != "id"]
        insert = f"INSERT INTO follow_up_ledger ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})"
        values = dict(zip(row.keys(), tuple(row)))
        with pytest.raises(sqlite3.IntegrityError):  # second active entry for the task
            conn.execute(insert, [{**values, "entry_id": "ful_" + "1" * 32}[c] for c in columns])
        with pytest.raises(sqlite3.IntegrityError):  # a pending task
            conn.execute(insert, [{**values, "entry_id": "ful_" + "2" * 32, "task_id": seeded["overdue_3"],
                                   "due_date": "2026-11-28"}[c] for c in columns])
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE follow_up_ledger SET due_date = '2026-12-06'")
        conn.execute("UPDATE follow_up_ledger SET suppression_reason = 'evidence_changed'")
        with pytest.raises(sqlite3.IntegrityError):  # never un-suppressed
            conn.execute("UPDATE follow_up_ledger SET suppression_reason = NULL")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE follow_up_ledger SET suppression_reason = 'canceled'")
    finally:
        conn.close()
    assert _status(harness, entry["entry_id"]) == ("suppressed", "evidence_changed")


def _segment_erasure_token(harness: Harness, rid: str, sid: int) -> tuple[str, str]:
    base = f"/v1/admin/recordings/{rid}/segments/{sid}/erasure"
    return base, _admin(harness, "POST", base + "/preview", json={"recording_id": rid, "segment_id": sid})["preview_token"]


def test_staging_makes_erasure_previews_stale_and_segment_erasure_deletes_entries(
    harness: Harness, seeded: dict
) -> None:
    item = _follow_up(harness, seeded["upcoming_accepted"])
    rid, sid = item["source"]["recording_id"], item["source"]["segment_id"]
    base, token = _segment_erasure_token(harness, rid, sid)
    entry = _stage_ok(harness, seeded["upcoming_accepted"])
    stale = harness.client.post(base, headers=harness.auth("admin"),
                                json={"recording_id": rid, "segment_id": sid, "preview_token": token, "confirm": True})
    assert _refused(stale)[:2] == (409, "stale_preview")

    base, token = _segment_erasure_token(harness, rid, sid)
    _admin(harness, "POST", base, json={"recording_id": rid, "segment_id": sid, "preview_token": token, "confirm": True})
    assert _count(harness) == 0
    assert harness.get(f"/v1/admin/follow-up-ledger/{entry['entry_id']}", scope="admin").status_code == 404
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()


def test_recording_wide_erasure_and_task_delete_cascade_remove_entries(harness: Harness, seeded: dict) -> None:
    entry = _stage_ok(harness, seeded["upcoming_accepted"])
    rid = entry["source"]["recording_id"]
    wide = f"/v1/admin/recordings/{rid}/transcript-erasure"
    token = _admin(harness, "POST", wide + "/preview", json={"recording_id": rid})["preview_token"]
    _accept(harness, seeded["overdue_3"])  # any change after the preview makes it stale
    assert _refused(harness.client.post(wide, headers=harness.auth("admin"), json={
        "recording_id": rid, "preview_token": token, "confirm": True}))[:2] == (409, "stale_preview")
    token = _admin(harness, "POST", wide + "/preview", json={"recording_id": rid})["preview_token"]
    _admin(harness, "POST", wide, json={"recording_id": rid, "preview_token": token, "confirm": True})
    assert _count(harness) == 0


def test_task_delete_cascades_to_ledger(harness: Harness, seeded: dict) -> None:
    _stage_ok(harness, seeded["upcoming_accepted"])
    conn = connect(harness.settings.db_path)  # foreign keys on
    try:
        conn.execute("DELETE FROM task_candidates WHERE id = ?", (seeded["upcoming_accepted"],))
    finally:
        conn.close()
    assert _count(harness) == 0


def _owner(harness: Harness, task_id: int) -> str | None:
    conn = connect(harness.settings.db_path)
    try:
        return conn.execute("SELECT owner_label FROM task_candidates WHERE id = ?", (task_id,)).fetchone()[0]
    finally:
        conn.close()


def _set_owner(harness: Harness, task_id: int, label: str | None) -> None:
    conn = connect(harness.settings.db_path)
    try:
        conn.execute("UPDATE task_candidates SET owner_label = ? WHERE id = ?", (label, task_id))
    finally:
        conn.close()


def test_old_poll_is_refused_after_aba_transitions_even_when_change_key_matches(
    harness: Harness, seeded: dict
) -> None:
    task_id = seeded["upcoming_accepted"]
    path = f"/v1/admin/tasks/{task_id}"
    owner = _owner(harness, task_id)

    def aba_complete() -> None:
        _admin(harness, "PUT", f"{path}/completion", json={})
        _admin(harness, "DELETE", f"{path}/completion")

    def aba_review() -> None:
        _accept(harness, task_id, "dismissed")
        _accept(harness, task_id, "accepted")

    revision = {"n": 0}

    def aba_cancel() -> None:
        _admin(harness, "POST", f"{path}/cancel", json={"expected_revision": revision["n"]})
        _admin(harness, "POST", f"{path}/restore", json={"expected_revision": revision["n"] + 1})
        revision["n"] += 2

    def aba_owner() -> None:
        _set_owner(harness, task_id, "Z" if owner != "Z" else "Y")
        _set_owner(harness, task_id, owner)

    for transition in (aba_complete, aba_review, aba_cancel, aba_owner):
        old = _follow_up(harness, task_id)
        transition()
        new = _follow_up(harness, task_id)
        # Same dedupe key and source: change_key semantics are unchanged...
        assert (new["change_key"], new["source"]) == (old["change_key"], old["source"]), transition.__name__
        # ...but the old poll is not a valid snapshot any more.
        assert new["evidence_key"] != old["evidence_key"], transition.__name__
        before = _count(harness)
        assert _refused(_stage_item(harness, old))[:2] == (409, "stale_follow_up_key"), transition.__name__
        assert _count(harness) == before
        # A fresh poll stages, and replaying that identical poll right after is idempotent.
        staged = _stage_item(harness, new).json()
        replay = _stage_item(harness, new).json()
        assert replay["changed"] is False and replay["entry_id"] == staged["entry_id"], transition.__name__


def test_owner_reassignment_suppresses_the_staged_entry(harness: Harness, seeded: dict) -> None:
    task_id = seeded["upcoming_accepted"]
    owner = _owner(harness, task_id)
    entry = _stage_ok(harness, task_id)
    _set_owner(harness, task_id, "Z" if owner != "Z" else "Y")
    _set_owner(harness, task_id, owner)  # moving it back never reactivates the entry
    assert _status(harness, entry["entry_id"]) == ("suppressed", "evidence_changed")
    conn = connect(harness.settings.db_path)
    try:  # only ids and counters are stored for the generation; no label, name or text
        row = conn.execute("SELECT * FROM follow_up_task_generations WHERE task_id = ?", (task_id,)).fetchone()
        assert tuple(row.keys()) == ("task_id", "generation") and row["generation"] >= 2
    finally:
        conn.close()


def test_admin_reads_take_no_writer_reservation_and_never_persist(harness: Harness, seeded: dict) -> None:
    task_id = seeded["upcoming_accepted"]  # due 2026-12-05
    entry = _stage_ok(harness, task_id, overdue_days=0)
    harness.clock.advance(days=5)  # 2026-12-06: expired for reads
    writer = connect(harness.settings.db_path)
    try:
        writer.execute("BEGIN IMMEDIATE")  # another process holds the write reservation
        assert _status(harness, entry["entry_id"]) == ("expired", "expired")
        listed = harness.get("/v1/admin/follow-up-ledger", scope="admin", task_id=task_id).json()["entries"]
        assert [(x["entry_id"], x["status"]) for x in listed] == [(entry["entry_id"], "expired")]
        writer.execute("ROLLBACK")
    finally:
        writer.close()

    conn = connect(harness.settings.db_path)
    try:
        # The read computed 'expired' but persisted nothing: the row is still unsuppressed.
        assert [tuple(row) for row in conn.execute("SELECT suppression_reason FROM follow_up_ledger")] == [(None,)]
        with read_snapshot(conn):
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("UPDATE follow_up_ledger SET suppression_reason = 'expired'")
        # Normal write transactions on the same connection are unaffected afterwards.
        with transaction(conn):
            conn.execute("UPDATE follow_up_ledger SET suppression_reason = 'expired'")
        with pytest.raises(sqlite3.IntegrityError):  # suppression stays terminal
            conn.execute("UPDATE follow_up_ledger SET suppression_reason = NULL")
    finally:
        conn.close()
    assert _status(harness, entry["entry_id"]) == ("suppressed", "expired")


def test_populated_version_12_archive_upgrades_unchanged_then_stages(harness: Harness, seeded: dict) -> None:
    tasks_before = harness.get("/v1/tasks", limit=200).json()
    follow_before = harness.get("/v1/follow-ups").json()
    db = harness.settings.db_path
    conn = sqlite3.connect(db)
    try:
        drop_schema_13_objects(conn)
        conn.execute("UPDATE schema_meta SET version = 12")
        conn.commit()
        dump = conn.execute("SELECT * FROM task_candidates ORDER BY id").fetchall()
    finally:
        conn.close()

    init_db(db)
    init_db(db)  # idempotent reopen

    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == SCHEMA_VERSION == 15
        assert conn.execute("SELECT * FROM task_candidates ORDER BY id").fetchall() == dump
        assert conn.execute("SELECT COUNT(*) FROM follow_up_ledger").fetchone()[0] == 0
    finally:
        conn.close()
    assert harness.get("/v1/tasks", limit=200).json() == tasks_before

    def without_evidence(page: dict[str, Any]) -> dict[str, Any]:
        # The rewind drops the generation counters, so the opaque evidence key may differ; it is
        # only an optimistic snapshot. Everything else, including change_key, is unchanged.
        return {**page, "follow_ups": [{k: v for k, v in i.items() if k != "evidence_key"}
                                       for i in page["follow_ups"]]}

    assert without_evidence(harness.get("/v1/follow-ups").json()) == without_evidence(follow_before)
    assert _stage_ok(harness, seeded["upcoming_accepted"])["changed"] is True
