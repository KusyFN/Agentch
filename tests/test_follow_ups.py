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
    assert extracted["owner"] == {"label": "A", "display_name": None, "status": "labeled"}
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


def test_follow_ups_require_read_scope_and_reject_writes(harness: Harness, seeded: dict) -> None:
    assert harness.client.get("/v1/follow-ups").status_code == 401
    assert harness.get("/v1/follow-ups", scope="ingest").status_code == 403
    assert harness.client.post("/v1/follow-ups", headers=harness.auth("read")).status_code == 405
