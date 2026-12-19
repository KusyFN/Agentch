"""A live transcript version alone cannot distinguish cancellation or completion after a restore."""

import json
import re

import pytest
from test_feed_reader import _copy_archive
from test_personal_tasks import accept, mine
from test_reminder_preview import owner_task
from test_transcript_feed import _admin, _correct_segment, _erase_transcript, _segment_ids

PATH = "/v1/tasks/progress"


def _read(harness, path=PATH, **params):
    response = harness.get(path, **params)
    assert response.status_code == 200
    return response.json()


def _progress(harness, **params):
    return _read(harness, **params)["tasks"]


def test_counter_changes_do_not_require_a_new_transcript_or_leak_notes(harness):
    rid, tid = owner_task(harness, reviewed=False)
    url = f"/v1/admin/tasks/{tid}"
    assert _progress(harness) == []
    before = mine(harness, include_task_progress=True)["task_progress"]
    assert before[0]["generation"] == before[0]["cancellation_revision"] == 0
    accept(harness, tid)
    approved, = _progress(harness)
    assert approved["generation"] == 1 and approved["cancellation_revision"] == 0
    assert set(approved) == {"task_id", "key", "generation", "cancellation_revision", "state_id"}
    assert approved["task_id"] == tid
    assert re.fullmatch("[0-9a-f]{64}", approved["key"]) and re.fullmatch("[0-9a-f]{64}", approved["state_id"])
    version = mine(harness)["confirmed"][0]["reminder"]["source_version"]
    _admin(harness, "PUT", url + "/completion", json={"note": "完了の私用メモ"})
    finished, = _progress(harness)
    assert finished["generation"] == 2 and finished["state_id"] != approved["state_id"]
    _admin(harness, "DELETE", url + "/completion")
    reopened, = _progress(harness)
    assert reopened["generation"] == 3 and reopened["state_id"] == approved["state_id"]
    _admin(harness, "POST", url + "/cancel", json={"expected_revision": 0, "reason": "非公開の理由"})
    canceled, = _progress(harness)
    assert canceled["generation"] == 3 and canceled["cancellation_revision"] == 1
    assert not mine(harness)["confirmed"]
    _admin(harness, "POST", url + "/restore", json={"expected_revision": 1})
    active, = _progress(harness)
    assert active["generation"] == 3 and active["cancellation_revision"] == 2
    assert active["key"] == approved["key"]
    assert mine(harness)["confirmed"][0]["reminder"]["source_version"] == version
    raw = json.dumps([approved, finished, reopened, canceled, active], ensure_ascii=False)
    assert all(value not in raw for value in (rid, "明日", "資料", "私用", "非公開", *harness.tokens.values()))

    # A transcription event is independently guarded and must not look like a task-only fork.
    _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "引き受けていません。")
    assert _progress(harness) == [active]
    _erase_transcript(harness, rid)
    assert _progress(harness) == []


def test_progress_pages_skip_untouched_tasks_and_preserve_cursor_order(harness):
    ids = []
    for i in range(6):
        _, tid = owner_task(harness, seed=6100 + i, reviewed=i % 2 == 0)
        ids.append(tid)
    _admin(harness, "POST", f"/v1/admin/tasks/{ids[-1]}/cancel", json={"expected_revision": 0})
    first = _read(harness, limit=2)
    second = _read(harness, limit=2, after_id=first["next_after_id"])
    assert first["next_after_id"] == ids[2] and second["next_after_id"] is None
    tasks = first["tasks"] + second["tasks"]
    assert [t["task_id"] for t in tasks] == ids[::2] + [ids[-1]]
    assert _progress(harness) == tasks and len({t["key"] for t in tasks}) == 4
    assert _progress(harness, after_id=ids[-1]) == []


@pytest.mark.parametrize("path", ["/v1/tasks", "/v1/tasks/mine", "/v1/tasks/confirmed-open", "/v1/follow-ups"])
def test_opt_in_progress_is_exactly_the_visible_page_without_the_lookahead(harness, path):
    owner_task(harness)
    owner_task(harness, seed=821)
    regular = _read(harness, path, limit=1)
    guarded = _read(harness, path, limit=1, include_task_progress=True)
    progress, = guarded.pop("task_progress")
    assert guarded == regular
    task, = next(regular[key] for key in ("tasks", "confirmed", "follow_ups") if key in regular)
    assert task["task_id"] == progress["task_id"]
    assert progress in _progress(harness)


def test_progress_scope_is_read_only_bounded_and_not_cacheable(harness):
    assert harness.client.get(PATH).status_code == 401
    for scope in ("admin", "ingest"):
        assert harness.get(PATH, scope=scope).status_code == 403
    for params in ({"after_id": -1}, {"after_id": 2**63}, {"limit": 0}, {"limit": 501}):
        assert harness.get(PATH, **params).status_code == 422
    response = harness.get(PATH)
    assert response.json() == {"tasks": [], "next_after_id": None}
    assert "no-store" in response.headers["cache-control"]
    assert harness.client.post(PATH, headers=harness.auth("read")).status_code == 405


def test_different_review_on_two_copies_with_the_same_count_has_a_different_state(harness, tmp_path):
    _, tid = owner_task(harness, reviewed=False)
    backup = tmp_path / "unreviewed.db"
    _copy_archive(harness.settings.db_path, backup)
    accept(harness, tid)
    accepted, = _progress(harness)
    _copy_archive(backup, harness.settings.db_path)
    _admin(harness, "PATCH", f"/v1/admin/tasks/{tid}", json={"review_state": "dismissed", "note": "保留"})
    dismissed, = _progress(harness)
    assert accepted["key"] == dismissed["key"]
    assert accepted["generation"] == dismissed["generation"] == 1
    assert accepted["cancellation_revision"] == dismissed["cancellation_revision"] == 0
    assert accepted["state_id"] != dismissed["state_id"]


def test_original_key_does_not_apply_to_a_reused_number_on_another_recording(harness, tmp_path):
    backup = tmp_path / "before-upload.db"
    _copy_archive(harness.settings.db_path, backup)
    owner_task(harness, seed=8750)
    first, = _progress(harness)
    _copy_archive(backup, harness.settings.db_path)
    owner_task(harness, seed=8751)
    second, = _progress(harness)
    assert first["task_id"] == second["task_id"] and first["key"] != second["key"]
    assert first["state_id"] != second["state_id"]
