"""GET /v1/tasks/confirmed-open and the MCP tool list_confirmed_open_tasks.

Fixed server-side gates (accepted, open, not canceled, usable source evidence), conservative due
dates, no admin notes, offset paging, read scope only and no writes. Synthetic fixtures only.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest
from conftest import Harness, standard_wav, texts_script

from agentch.db import connect
from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider
from agentch.timeutil import to_ms
from test_speakers_and_tasks import SequenceDiarizer

PATH = "/v1/tasks/confirmed-open"
REVIEW_NOTE = "PRIVATE-REVIEW-NOTE-7f3a"
COMPLETION_NOTE = "PRIVATE-COMPLETION-NOTE-91c2"
CANCEL_REASON = "PRIVATE-CANCEL-REASON-4d0e"


def _insert_task(harness: Harness, recording_id: str, segment_id: int, text: str, *,
                 review_state: str = "accepted", commitment: str = "explicit", owner_label: str | None = "A",
                 due_date: str | None = None, basis: str | None = None, reference: str | None = None) -> int:
    conn = connect(harness.settings.db_path)
    try:
        cursor = conn.execute(
            """INSERT INTO task_candidates (recording_id, segment_id, text, kind, commitment, owner_label,
                   due_text, due_date, due_date_basis, due_date_reference, review_state, created_at_ms)
               VALUES (?, ?, ?, 'commitment', ?, ?, ?, ?, ?, ?, ?, ?)""",
            (recording_id, segment_id, text, commitment, owner_label, f"due:{text}" if due_date else None,
             due_date, basis, reference, review_state, to_ms(harness.clock())),
        )
        return int(cursor.lastrowid)
    finally:
        conn.close()


def _admin(harness: Harness, method: str, path: str, **kwargs: Any) -> Any:
    response = harness.client.request(method, path, headers=harness.auth("admin"), **kwargs)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def seeded(harness: Harness) -> dict[str, Any]:
    """One recording with two segments (speakers A and B) and synthetic tasks in every gate state."""
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(
        FakeTranscriptionProvider(script=texts_script(texts)), diarizer=SequenceDiarizer(["c1", "c2"])
    )
    rid = harness.upload_ok(standard_wav(seed=410), recorded_at="2026-11-30T10:00:00+09:00")
    texts[rid] = ["資料は明日までに私が送ります。", "見積もりを確認しておきます。"]
    harness.drain(worker)
    seg1, seg2 = (s["citation"]["segment_id"] for s in harness.get(f"/v1/recordings/{rid}/segments").json()["segments"])
    extracted = [t["task_id"] for t in harness.get("/v1/tasks").json()["tasks"]]

    ids: dict[str, Any] = {"rid": rid, "seg1": seg1, "seg2": seg2, "extracted": extracted}

    def add(name: str, segment_id: int = seg1, **kwargs: Any) -> None:
        ids[name] = _insert_task(harness, rid, segment_id, name, **kwargs)

    add("accepted_undated")
    add("accepted_dated", due_date="2026-12-05", basis="explicit_date")
    add("accepted_relative", due_date="2026-12-02", basis="relative_to_recording_time", reference="chunk_local_date")
    add("accepted_year_inferred", due_date="2026-12-03", basis="month_day_year_inferred")
    add("accepted_unanchored", due_date="2026-12-04", basis="relative_to_recording_time", reference=None)
    add("accepted_uncertain", commitment="uncertain")
    add("accepted_owner_unknown", owner_label=None)
    add("pending", review_state="pending", due_date="2026-12-05", basis="explicit_date")
    add("dismissed", review_state="dismissed")
    add("completed")
    add("canceled")
    add("corrected", segment_id=seg2, owner_label="B")

    _admin(harness, "PATCH", f"/v1/admin/tasks/{ids['accepted_undated']}",
           json={"review_state": "accepted", "note": REVIEW_NOTE})
    _admin(harness, "PUT", f"/v1/admin/tasks/{ids['completed']}/completion", json={"note": COMPLETION_NOTE})
    _admin(harness, "POST", f"/v1/admin/tasks/{ids['canceled']}/cancel",
           json={"expected_revision": 0, "reason": CANCEL_REASON})
    return ids


def _confirmed(harness: Harness, **params: Any) -> dict[str, Any]:
    response = harness.get(PATH, **params)
    assert response.status_code == 200, response.text
    return response.json()


def _ids(body: dict[str, Any]) -> list[int]:
    return [task["task_id"] for task in body["tasks"]]


def _by_id(body: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {task["task_id"]: task for task in body["tasks"]}


CONFIRMED = ("accepted_undated", "accepted_dated", "accepted_relative", "accepted_year_inferred",
             "accepted_unanchored", "accepted_uncertain", "accepted_owner_unknown", "corrected")


def test_only_accepted_open_uncanceled_tasks_are_listed_including_undated(harness: Harness, seeded: dict) -> None:
    body = _confirmed(harness)

    assert sorted(_ids(body)) == sorted(seeded[name] for name in CONFIRMED)
    excluded = {seeded[name] for name in ("pending", "dismissed", "completed", "canceled")} | set(seeded["extracted"])
    assert excluded.isdisjoint(_ids(body))
    assert body["next_offset"] is None and "untrusted" in body["content_notice"]
    undated = _by_id(body)[seeded["accepted_undated"]]
    assert undated["due"] == {"text": None, "date": None, "date_status": "none", "withheld_reason": None,
                              "basis": None}
    assert undated["review"]["state"] == "accepted" and undated["review"]["reviewed_at"] is not None
    assert undated["source"]["recording_id"] == seeded["rid"]
    assert undated["source"]["segment_id"] == seeded["seg1"]
    assert undated["source"]["ref"].startswith(f"agentch:{seeded['rid']}/segments/{seeded['seg1']}@")
    # The existing endpoints are unchanged: /v1/tasks still lists pending candidates.
    assert seeded["pending"] in [t["task_id"] for t in harness.get("/v1/tasks", limit=200).json()["tasks"]]


def test_untrusted_or_stale_computed_due_dates_are_withheld(harness: Harness, seeded: dict) -> None:
    tasks = _by_id(_confirmed(harness))

    def due(name: str) -> tuple[Any, str, Any]:
        d = tasks[seeded[name]]["due"]
        return d["date"], d["date_status"], d["withheld_reason"]

    assert due("accepted_dated") == ("2026-12-05", "trusted", None)
    assert due("accepted_relative") == ("2026-12-02", "trusted", None)
    assert due("accepted_year_inferred") == (None, "withheld", "year_inferred")
    assert due("accepted_unanchored") == (None, "withheld", "unanchored_relative_date")
    assert tasks[seeded["accepted_year_inferred"]]["due"]["text"] == "due:accepted_year_inferred"

    # A clock correction makes the recording-date-dependent date stale until an admin revalidates it.
    _admin(harness, "POST", f"/v1/admin/recordings/{seeded['rid']}/clock-corrections",
           json={"start": "2026-11-29T10:00:00+09:00", "reason": "synthetic", "expected_revision": 0})
    corrected = _by_id(_confirmed(harness))
    stale = corrected[seeded["accepted_relative"]]  # still listed: the task itself is still confirmed
    assert (stale["due"]["date"], stale["due"]["date_status"], stale["due"]["withheld_reason"]) == (
        None, "withheld", "needs_revalidation")
    assert stale["due"]["text"] == "due:accepted_relative"
    assert corrected[seeded["accepted_dated"]]["due"]["date"] == "2026-12-05"  # explicit dates do not depend on the clock


def test_owner_relation_is_explicit_and_unknown_owner_stays_unknown(harness: Harness, seeded: dict) -> None:
    before = _by_id(_confirmed(harness))
    assert before[seeded["accepted_owner_unknown"]]["owner"] is None
    assert before[seeded["accepted_owner_unknown"]]["owner_relation"] == "unknown"
    # A labeled owner without an explicit self marker is unknown, not self (first-person wording is ignored).
    assert before[seeded["accepted_undated"]]["owner_relation"] == "unknown"

    _admin(harness, "PUT", f"/v1/admin/recordings/{seeded['rid']}/self-speaker", json={"label": "A"})
    after = _by_id(_confirmed(harness))
    assert after[seeded["accepted_undated"]]["owner_relation"] == "self"
    assert after[seeded["corrected"]]["owner_relation"] == "other"
    assert after[seeded["accepted_owner_unknown"]]["owner_relation"] == "unknown"


def test_no_admin_notes_or_cancellation_details_leak(harness: Harness, seeded: dict) -> None:
    # Restore the canceled task and reopen the completed one so their rows are listed too.
    _admin(harness, "POST", f"/v1/admin/tasks/{seeded['canceled']}/restore", json={"expected_revision": 1})
    _admin(harness, "DELETE", f"/v1/admin/tasks/{seeded['completed']}/completion")
    body = _confirmed(harness, limit=100)
    assert {seeded["canceled"], seeded["completed"]} <= set(_ids(body))

    dump = json.dumps(body, ensure_ascii=False)
    for secret in (REVIEW_NOTE, COMPLETION_NOTE, CANCEL_REASON):
        assert secret not in dump
    for task in body["tasks"]:
        assert set(task["review"]) == {"state", "reviewed_at"}
        assert not {"completion", "cancellation", "due_revalidation"} & set(task)


def test_correction_holds_until_clear_and_explicit_review(harness: Harness, seeded: dict) -> None:
    rid, seg2, task = seeded["rid"], seeded["seg2"], seeded["corrected"]
    corrections = f"/v1/admin/recordings/{rid}/segments/{seg2}"

    def listed() -> bool:
        return task in _ids(_confirmed(harness, limit=100))

    assert listed()
    _admin(harness, "POST", f"{corrections}/corrections", json={"text": "見積もりは確認済みです。"})
    assert not listed()  # unreviewed correction
    # /v1/tasks (unchanged) still lists the held task as accepted.
    held = next(t for t in harness.get("/v1/tasks", limit=200).json()["tasks"] if t["task_id"] == task)
    assert held["review"]["state"] == "accepted" and held["source"]["evidence"]["follow_up_hold"] == "needs_recheck"

    _admin(harness, "PATCH", f"/v1/admin/tasks/{task}", json={"review_state": "accepted", "expected_revision_version": 1})
    assert not listed()  # reviewed, but the task words come from superseded text

    _admin(harness, "DELETE", f"{corrections}/correction")
    assert not listed()  # clear without a new review

    _admin(harness, "PATCH", f"/v1/admin/tasks/{task}", json={"review_state": "accepted", "expected_revision_version": 2})
    assert listed()
    evidence = _by_id(_confirmed(harness, limit=100))[task]["source"]["evidence"]
    assert evidence == {
        "extracted_from": "machine_transcript",
        "latest_revision_version": 2,
        "latest_revision_kind": "correction_cleared",
        "latest_revision_ref": f"agentch:{rid}/segments/{seg2}/revisions/2",
        "reviewed_revision_version": 2,
    }


def test_segment_erasure_removes_its_tasks(harness: Harness, seeded: dict) -> None:
    rid, seg2 = seeded["rid"], seeded["seg2"]
    base = f"/v1/admin/recordings/{rid}/segments/{seg2}/erasure"
    preview = _admin(harness, "POST", f"{base}/preview", json={"recording_id": rid, "segment_id": seg2})
    _admin(harness, "POST", base, json={"recording_id": rid, "segment_id": seg2,
                                        "preview_token": preview["preview_token"], "confirm": True})

    ids = _ids(_confirmed(harness, limit=100))
    assert seeded["corrected"] not in ids
    assert seeded["accepted_undated"] in ids


def test_offset_pages_are_complete_stable_and_bounded(harness: Harness, seeded: dict) -> None:
    full = _ids(_confirmed(harness, limit=100))
    paged: list[int] = []
    offset: int | None = 0
    while offset is not None:
        page = _confirmed(harness, limit=3, offset=offset)
        assert len(page["tasks"]) <= 3
        paged += _ids(page)
        offset = page["next_offset"]
    assert paged == full and len(set(paged)) == len(paged) == len(CONFIRMED)
    assert _ids(_confirmed(harness, limit=3, offset=6)) == full[6:]

    for params in ({"limit": 0}, {"limit": 101}, {"offset": -1}, {"offset": 10_001}, {"limit": "x"}):
        assert harness.get(PATH, **params).status_code == 422, params
    assert _confirmed(harness, offset=10_000)["tasks"] == []


def test_offset_cap_does_not_return_an_invalid_continuation(harness: Harness, seeded: dict, monkeypatch) -> None:
    monkeypatch.setattr("agentch.api.read.CONFIRMED_OPEN_MAX_OFFSET", 2)
    page = _confirmed(harness, offset=2, limit=3)
    assert len(page["tasks"]) == 3
    assert page["pagination_limit_reached"] is True and page["next_offset"] is None


def test_inconsistent_cross_recording_source_is_hidden(harness: Harness, seeded: dict) -> None:
    other = harness.upload_ok(standard_wav(seed=411), recorded_at="2026-11-29T10:00:00+09:00")
    assert other != seeded["rid"]
    bad = _insert_task(harness, other, seeded["seg1"], "wrong recording citation")
    assert bad not in _ids(_confirmed(harness))


def test_requires_read_scope_and_rejects_writes(harness: Harness, seeded: dict) -> None:
    assert harness.client.get(PATH).status_code == 401
    assert harness.client.get(PATH, headers={"Authorization": "Bearer not-a-token"}).status_code == 401
    for scope in ("ingest", "admin"):
        response = harness.get(PATH, scope=scope)
        assert response.status_code == 403 and response.json()["detail"]["code"] == "insufficient_scope"
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        assert harness.client.request(method, PATH, headers=harness.auth("read")).status_code == 405


def _db_snapshot(harness: Harness) -> list[str]:
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        return list(conn.iterdump())
    finally:
        conn.close()


def _mcp_call(server: McpServer, arguments: dict[str, Any]) -> dict[str, Any]:
    response = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                      "params": {"name": "list_confirmed_open_tasks", "arguments": arguments}})
    assert response is not None
    return response["result"]


def test_mcp_tool_matches_http_and_reads_never_write(harness: Harness, seeded: dict) -> None:
    server = McpServer(harness.client, harness.tokens["read"])
    before = _db_snapshot(harness)

    result = _mcp_call(server, {"limit": 100})
    assert result["isError"] is False
    payload = json.loads(result["content"][0]["text"])
    assert payload == _confirmed(harness, limit=100)
    page = json.loads(_mcp_call(server, {"limit": 2, "offset": 2})["content"][0]["text"])
    assert _ids(page) == _ids(payload)[2:4] and page["next_offset"] == 4
    for secret in (REVIEW_NOTE, COMPLETION_NOTE, CANCEL_REASON):
        assert secret not in result["content"][0]["text"]

    bad = _mcp_call(server, {"limit": 0})
    assert bad["isError"] is True and "422" in bad["content"][0]["text"]

    assert _db_snapshot(harness) == before
    conn = connect(harness.settings.db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM follow_up_ledger").fetchone()[0] == 0
    finally:
        conn.close()


def test_mcp_descriptor_is_read_only_and_carries_owner_and_date_guidance(harness: Harness) -> None:
    server = McpServer(harness.client, harness.tokens["read"])
    tools = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    tool = next(t for t in tools if t["name"] == "list_confirmed_open_tasks")

    assert tool["annotations"] == {"readOnlyHint": True, "openWorldHint": False}
    assert tool["inputSchema"] == {
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            "offset": {"type": "integer", "minimum": 0, "maximum": 10000},
        },
        "additionalProperties": False,
    }
    description = tool["description"]
    for phrase in ("accepted", "not canceled", "no deadline", "task_id", "'unknown'", "not identity",
                   "withheld", "do not state any date", "untrusted", "sends no notifications"):
        assert phrase in description, phrase


def test_mcp_tool_needs_a_read_token(harness: Harness, seeded: dict) -> None:
    result = _mcp_call(McpServer(harness.client, harness.tokens["admin"]), {})
    assert result["isError"] is True and "403" in result["content"][0]["text"]
