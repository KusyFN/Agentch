"""Read-only follow-up queue: filtering, server-timezone windows, stable order and cursors."""

from __future__ import annotations

import pytest
from conftest import Harness, standard_wav, texts_script

from agentch.db import connect
from agentch.providers import FakeTranscriptionProvider
from agentch.timeutil import to_ms
from test_speakers_and_tasks import SequenceDiarizer

# The harness clock is 2026-12-01 03:00 UTC = 2026-12-01 12:00 Asia/Tokyo.
TODAY = "2026-12-01"


def _insert_task(harness: Harness, recording_id: str, segment_id: int, text: str, *, due_date: str | None,
                 basis: str | None = "explicit_date", commitment: str = "explicit",
                 review_state: str = "pending") -> int:
    conn = connect(harness.settings.db_path)
    try:
        cursor = conn.execute(
            """INSERT INTO task_candidates (recording_id, segment_id, text, kind, commitment, owner_label,
                   due_text, due_date, due_date_basis, review_state, created_at_ms)
               VALUES (?, ?, ?, 'commitment', ?, 'A', ?, ?, ?, ?, ?)""",
            (recording_id, segment_id, text, commitment, due_date, due_date, basis, review_state,
             to_ms(harness.clock())),
        )
        return int(cursor.lastrowid)
    finally:
        conn.close()


@pytest.fixture
def seeded(harness: Harness) -> dict[str, int]:
    """One extracted task (due 2026-12-01, relative to a trusted recording time) plus synthetic rows."""
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(
        FakeTranscriptionProvider(script=texts_script(texts)), diarizer=SequenceDiarizer(["c1", "c2"])
    )
    recording_id = harness.upload_ok(standard_wav(seed=70), recorded_at="2026-11-30T10:00:00+09:00")
    texts[recording_id] = ["資料は明日までに私が送ります。", "よろしくお願いします"]
    harness.drain(worker)
    (extracted,) = harness.get("/v1/tasks").json()["tasks"]
    segment_id = extracted["source"]["segment_id"]

    def add(name: str, **kwargs: object) -> None:
        ids[name] = _insert_task(harness, recording_id, segment_id, name, **kwargs)  # type: ignore[arg-type]

    ids = {"extracted": extracted["task_id"]}
    add("overdue_3", due_date="2026-11-28")
    add("overdue_10", due_date="2026-11-21")
    add("upcoming_accepted", due_date="2026-12-05", review_state="accepted")
    add("same_day_later_id", due_date="2026-12-01")
    add("dismissed", due_date="2026-12-02", review_state="dismissed")
    add("uncertain", due_date="2026-12-02", commitment="uncertain")
    add("year_inferred", due_date="2026-12-03", basis="month_day_year_inferred")
    add("no_date", due_date=None, basis=None)
    add("far_future", due_date="2026-12-20")
    return ids


def _follow_ups(harness: Harness, **params: object) -> dict:
    response = harness.get("/v1/follow-ups", **params)
    assert response.status_code == 200, response.text
    return response.json()


def test_only_explicit_live_tasks_with_trusted_due_dates_inside_the_window(harness: Harness, seeded: dict) -> None:
    body = _follow_ups(harness)

    assert (body["today"], body["timezone"]) == (TODAY, "Asia/Tokyo")
    assert body["window"] == {"earliest_due": "2026-11-24", "latest_due": "2026-12-08"}
    assert [item["task_id"] for item in body["follow_ups"]] == [
        seeded["overdue_3"], seeded["extracted"], seeded["same_day_later_id"], seeded["upcoming_accepted"],
    ]
    assert [(item["urgency"], item["days_until_due"]) for item in body["follow_ups"]] == [
        ("overdue", -3), ("due_today", 0), ("due_today", 0), ("upcoming", 4),
    ]
    extracted = body["follow_ups"][1]
    assert {k: extracted["owner"][k] for k in ("label", "display_name", "status")} == {
        "label": "A", "display_name": None, "status": "labeled",
    }
    assert extracted["owner_relation"] == "unknown"
    assert extracted["source"]["segment_id"] > 0 and extracted["source"]["recording_id"].startswith("rec_")
    assert extracted["change_key"] == f"task-{seeded['extracted']}:2026-12-01:pending"
    assert body["next_cursor"] is None


def test_window_is_bounded_and_follows_the_injected_clock(harness: Harness, seeded: dict) -> None:
    wide = _follow_ups(harness, overdue_days=30, due_within_days=30)
    assert {seeded["overdue_10"], seeded["far_future"]} <= {item["task_id"] for item in wide["follow_ups"]}
    assert harness.get("/v1/follow-ups", overdue_days=31).status_code == 422
    assert harness.get("/v1/follow-ups", due_within_days=31).status_code == 422

    # 15:00 UTC on Dec 1 is already Dec 2 in Tokyo: the day boundary uses the configured timezone.
    harness.clock.advance(hours=12)
    body = _follow_ups(harness, overdue_days=0, due_within_days=0)
    assert body["today"] == "2026-12-02"
    assert body["follow_ups"] == []


def test_cursor_pages_are_stable_and_complete(harness: Harness, seeded: dict) -> None:
    first = _follow_ups(harness, limit=3)
    second = _follow_ups(harness, limit=3, cursor=first["next_cursor"])

    assert len(first["follow_ups"]) == 3 and second["next_cursor"] is None
    paged = [item["change_key"] for item in first["follow_ups"] + second["follow_ups"]]
    assert paged == [item["change_key"] for item in _follow_ups(harness)["follow_ups"]]
    assert harness.get("/v1/follow-ups", cursor="'; DROP TABLE x").status_code == 422


def test_change_key_changes_only_on_review_change_and_dismissal_removes(harness: Harness, seeded: dict) -> None:
    before = {i["task_id"]: i["change_key"] for i in _follow_ups(harness)["follow_ups"]}
    assert before == {i["task_id"]: i["change_key"] for i in _follow_ups(harness)["follow_ups"]}

    path = f"/v1/admin/tasks/{seeded['overdue_3']}"
    assert harness.client.patch(path, headers=harness.auth("admin"), json={"review_state": "accepted"}).status_code == 200
    after = {i["task_id"]: i["change_key"] for i in _follow_ups(harness)["follow_ups"]}
    assert after[seeded["overdue_3"]].endswith(":accepted")
    assert {k: v for k, v in after.items() if k != seeded["overdue_3"]} == {
        k: v for k, v in before.items() if k != seeded["overdue_3"]
    }

    assert harness.client.patch(path, headers=harness.auth("admin"), json={"review_state": "dismissed"}).status_code == 200
    assert seeded["overdue_3"] not in {i["task_id"] for i in _follow_ups(harness)["follow_ups"]}


def test_cursor_walk_across_local_midnight_keeps_the_first_page_window(harness: Harness, seeded: dict) -> None:
    first = _follow_ups(harness, limit=2)
    # 13 hours later it is 2026-12-02 01:00 in Tokyo; the second page still uses 2026-12-01.
    harness.clock.advance(hours=13)
    second = _follow_ups(harness, limit=2, cursor=first["next_cursor"])

    assert (second["today"], second["window"]) == (first["today"], first["window"])
    assert [(i["task_id"], i["urgency"], i["days_until_due"]) for i in second["follow_ups"]] == [
        (seeded["same_day_later_id"], "due_today", 0), (seeded["upcoming_accepted"], "upcoming", 4),
    ]
    assert second["next_cursor"] is None
    # A fresh first page uses the new local date.
    assert _follow_ups(harness)["today"] == "2026-12-02"


def test_stale_forged_and_old_format_cursors_are_rejected(harness: Harness, seeded: dict) -> None:
    cursor = _follow_ups(harness, limit=1)["next_cursor"]
    harness.clock.advance(days=2)
    expired = harness.get("/v1/follow-ups", cursor=cursor)
    assert (expired.status_code, expired.json()["detail"]["code"]) == (410, "cursor_expired")

    future = harness.get("/v1/follow-ups", cursor=f"2027-01-01~2026-12-01~{seeded['extracted']}")
    assert (future.status_code, future.json()["detail"]["code"]) == (410, "cursor_expired")
    for malformed in (f"2026-12-01~{seeded['extracted']}", "2026-13-40~2026-12-01~1", "2026-12-03~2026-02-30~1"):
        response = harness.get("/v1/follow-ups", cursor=malformed)
        assert (response.status_code, response.json()["detail"]["code"]) == (422, "invalid_cursor")


def _admin(harness: Harness, method: str, path: str, **kwargs: object):
    return harness.client.request(method, path, headers=harness.auth("admin"), **kwargs)


def test_completing_an_accepted_task_removes_it_from_follow_ups_and_reopening_restores_it(
    harness: Harness, seeded: dict
) -> None:
    task_id = seeded["upcoming_accepted"]
    path = f"/v1/admin/tasks/{task_id}/completion"
    before = next(i for i in _follow_ups(harness)["follow_ups"] if i["task_id"] == task_id)
    assert before["completion"] == {"status": "open", "completed_at": None, "note": None}

    done = _admin(harness, "PUT", path, json={"note": "送付済み"})
    assert done.status_code == 200, done.text
    assert done.json()["completion"] == {"status": "completed", "completed_at": "2026-12-01T03:00:00.000Z",
                                         "note": "送付済み"}
    assert done.json()["source"] == before["source"] and done.json()["review"] == before["review"]
    assert task_id not in {i["task_id"] for i in _follow_ups(harness)["follow_ups"]}

    # Repeating keeps the first completion time.
    harness.clock.advance(hours=1)
    again = _admin(harness, "PUT", path, json={})
    assert again.json()["completion"]["completed_at"] == "2026-12-01T03:00:00.000Z"

    completed = harness.get("/v1/tasks", completion="completed").json()["tasks"]
    assert [t["task_id"] for t in completed] == [task_id]
    assert task_id not in {t["task_id"] for t in harness.get("/v1/tasks", completion="open").json()["tasks"]}
    assert harness.get("/v1/tasks", completion="done").status_code == 422

    reopened = _admin(harness, "DELETE", path)
    assert reopened.status_code == 200
    assert reopened.json()["completion"] == {"status": "open", "completed_at": None, "note": None}
    after = next(i for i in _follow_ups(harness)["follow_ups"] if i["task_id"] == task_id)
    assert after["change_key"] == before["change_key"]


def test_only_accepted_tasks_can_be_completed_and_completed_tasks_keep_accepted(
    harness: Harness, seeded: dict
) -> None:
    for name in ("extracted", "dismissed"):  # pending and dismissed
        response = _admin(harness, "PUT", f"/v1/admin/tasks/{seeded[name]}/completion", json={})
        assert (response.status_code, response.json()["detail"]["code"]) == (409, "task_not_accepted")
    missing = _admin(harness, "PUT", "/v1/admin/tasks/999999/completion", json={})
    assert (missing.status_code, missing.json()["detail"]["code"]) == (404, "task_not_found")
    assert _admin(harness, "DELETE", "/v1/admin/tasks/999999/completion").status_code == 404
    assert _admin(harness, "PUT", f"/v1/admin/tasks/{seeded['upcoming_accepted']}/completion",
                  json={"extra": 1}).status_code == 422

    task_path = f"/v1/admin/tasks/{seeded['upcoming_accepted']}"
    assert _admin(harness, "PUT", f"{task_path}/completion", json={}).status_code == 200
    blocked = _admin(harness, "PATCH", task_path, json={"review_state": "dismissed"})
    assert (blocked.status_code, blocked.json()["detail"]["code"]) == (409, "task_completed")
    assert harness.get("/v1/tasks", completion="completed").json()["tasks"][0]["review"]["state"] == "accepted"


def test_completion_endpoints_require_admin_scope(harness: Harness, seeded: dict) -> None:
    path = f"/v1/admin/tasks/{seeded['upcoming_accepted']}/completion"
    for scope in ("read", "ingest"):
        assert harness.client.put(path, headers=harness.auth(scope), json={}).status_code == 403
        assert harness.client.delete(path, headers=harness.auth(scope)).status_code == 403
    assert harness.client.put(path, json={}).status_code == 401


def test_follow_ups_require_read_scope_and_reject_writes(harness: Harness, seeded: dict) -> None:
    assert harness.client.get("/v1/follow-ups").status_code == 401
    assert harness.get("/v1/follow-ups", scope="ingest").status_code == 403
    assert harness.client.post("/v1/follow-ups", headers=harness.auth("read")).status_code == 405
