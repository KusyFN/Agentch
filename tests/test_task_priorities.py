"""Keep confirmed deadlines visible even after many unreviewed suggestions."""

import json
import os
from statistics import median, quantiles
from time import perf_counter

import httpx
import pytest
from test_japanese_answers import MY_TASKS, ask, reader
from test_personal_tasks import PATH, accept, mark, mine, record
from test_reminder_preview import owner_task
from test_restored_evidence import _invoke
from test_task_history import _close
from test_transcript_feed import _admin, _correct_segment, _segment_ids


@pytest.fixture
def backlog(harness):
    pending = [f"私が仮の資料{i}を確認します。" for i in range(12)]
    promises = [
        "私が備品を確認します。",
        "私が12月1日までに会場を予約します。",
        "私が2026年12月6日までに草案を確認します。",
        "私が2026年11月30日までに仕様を確認します。",
        "私が明日までに会議録を提出します。",
        "私が今日までに見積書を送ります。",
    ]
    rid = record(harness, "".join(pending + promises), seed=9690)
    mark(harness, rid)
    rows = {item["text"]: item["task_id"] for item in mine(harness)["needs_review"]}
    assert len(rows) == 18
    for text in promises:
        accept(harness, rows[text])
    # A guessed year has no priority over any trusted deadline.
    return [rows[t] for t in reversed(promises)]


def test_answer_selects_across_all_eligible_promises_without_changing_the_poll(harness, reader, backlog):
    answer = ask(reader, MY_TASKS)
    assert [s["task_id"] for s in answer["sources"][:6]] == backlog
    assert "見積書" in answer["answer"] and "会議録" in answer["answer"]
    assert "期限 2026-12-01・今日" in answer["answer"] and "期限 2026-12-02・明日" in answer["answer"]
    assert "期限 2026-11-30・期限超過" in answer["answer"]
    assert "未確認の候補" in answer["answer"] and "10件" in answer["answer"]
    assert answer["status"] == "partial" and len(answer["sources"]) == 8
    assert answer["more"] == {"name": "list_my_tasks", "arguments": {}}
    # Ordinary sync still walks all IDs once, with no ranking or extra fields.
    ids = []
    cursor = 0
    while True:
        page = mine(harness, limit=4, after_id=cursor)
        assert set(page) == {"content_notice", "confirmed", "needs_review", "next_after_id"}
        ids.extend(sorted(t["task_id"] for k in ("confirmed", "needs_review") for t in page[k]))
        cursor = page["next_after_id"]
        if cursor is None:
            break
    assert len(ids) == 18 and ids == sorted(set(ids)) and set(backlog) <= set(ids)


def test_summary_counts_hidden_accepted_items_and_distinguishes_held_dates(harness, reader, backlog):
    sample = mine(harness, view="priorities", limit=2)
    assert sample["view"] == "priorities" and sample["as_of"] == "2026-12-01"
    assert sample["eligible"] == {"confirmed": 6, "needs_review": 12}
    assert [t["task_id"] for t in sample["confirmed"]] == backlog[:2]
    assert sample["needs_review"] == [] and sample["next_after_id"] is None
    error, text = _invoke(reader, "list_my_tasks", view="priorities", limit=6)
    assert not error and json.loads(text) == mine(harness, view="priorities", limit=6)
    rows = json.loads(text)["confirmed"]
    assert rows[4]["due"]["date_status"] == "withheld" and rows[4]["due"]["date"] is None
    assert rows[5]["due"]["date_status"] == "none"


def test_priority_order_is_recomputed_at_jst_midnight_and_after_changes(harness, reader, backlog):
    harness.clock.advance(hours=12)
    sample = mine(harness, view="priorities", limit=3)
    assert sample["as_of"] == "2026-12-02"
    assert [i["task_id"] for i in sample["confirmed"]] == [backlog[1], backlog[0], backlog[2]]
    _close(harness, backlog[1], "complete")
    _close(harness, backlog[0], "cancel")
    updated = ask(reader, MY_TASKS)
    assert updated["sources"][0]["task_id"] == backlog[2]
    assert "見積書" not in updated["answer"] and "会議録" not in updated["answer"]
    rid = updated["sources"][0]["recording_id"]
    _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "その約束は訂正します。")
    assert ask(reader, MY_TASKS)["status"] == "no_evidence"


@pytest.mark.parametrize("params", [{"task_id": 1}, {"after_id": 1}, {"view": "anything"}])
def test_sample_cannot_silently_become_a_cursor_page(harness, params):
    assert harness.get(PATH, **{"view": "priorities", **params}).status_code == 422


@pytest.mark.parametrize("fault", [
    "legacy", "counts", "duplicate", "untrusted_date", "uncertain", "mismatch", "revision", "no_speaker",
])
def test_an_invalid_task_sample_cannot_become_an_owner_answer(harness, reader, backlog, monkeypatch, fault):
    get = harness.client.get

    def broken(path, **kwargs):
        response = get(path, **kwargs)
        body = response.json()
        first = (body["confirmed"] or body["needs_review"])[0]
        if fault == "legacy":
            body.pop("view", None)
        elif fault == "counts":
            body["eligible"] = {"confirmed": True, "needs_review": 0}
        elif fault == "duplicate":
            for group in ("confirmed", "needs_review"):
                if len(body[group]) >= 2:
                    body[group][1] = first
                    break
        elif fault == "untrusted_date":
            first["due"].update(date="2026-12-01", date_status="withheld")
        elif fault == "uncertain":
            first["commitment"] = "uncertain"
        elif fault == "revision":
            first["source"]["evidence"]["latest_revision_version"] = 1
        elif fault == "no_speaker":
            first["source_speaker"]["speaker_id"] = first["owner"]["speaker_id"] = None
        else:
            first["owner"] = None
        return httpx.Response(200, json=body, request=response.request)

    monkeypatch.setattr(harness.client, "get", broken)
    assert "見積書" not in ask(reader, MY_TASKS, error=True)


def test_only_active_owner_promises_compete_for_the_sample(harness, reader):
    owner_task(harness, seed=9691, text="動画で私が今日までに資料を提出します。")
    other, _ = owner_task(harness, seed=9692, text="私が今日までに見本を提出します。")
    mark(harness, other, "B")
    _, valid = owner_task(harness, seed=9693, text="私が2026年12月8日までに議事録を提出します。")
    answer = ask(reader, MY_TASKS)
    assert [s["task_id"] for s in answer["sources"]] == [valid]
    assert answer["status"] == "answered" and "動画" not in str(answer)


def test_reviewing_a_cleared_correction_can_restore_the_promise_with_its_current_reference(harness, reader):
    rid, tid = owner_task(harness, seed=9694)
    sid = _segment_ids(harness, rid)[0]
    _correct_segment(harness, rid, sid, "発言を訂正しました。")
    _admin(harness, "DELETE", f"/v1/admin/recordings/{rid}/segments/{sid}/correction")
    assert ask(reader, MY_TASKS)["status"] == "no_evidence"
    _admin(harness, "PATCH", f"/v1/admin/tasks/{tid}",
           json={"review_state": "accepted", "expected_revision_version": 2})
    quote, = ask(reader, MY_TASKS)["sources"]
    assert quote["task_id"] == tid and quote["evidence_ref"].endswith("/revisions/2")


def test_when_more_than_eight_promises_are_confirmed_the_counts_and_progress_only_cover_their_scope(
    harness, reader, backlog,
):
    for item in mine(harness)["needs_review"][:4]:
        accept(harness, item["task_id"])
    sample = mine(harness, view="priorities", limit=8, include_task_progress=True, include_source_versions=True)
    assert sample["eligible"] == {"confirmed": 10, "needs_review": 8}
    assert len(sample["confirmed"]) == 8 and not sample["needs_review"]
    assert {p["task_id"] for p in sample["task_progress"]} == {t["task_id"] for t in sample["confirmed"]}
    assert set(sample["source_versions"]) == {t["source"]["recording_id"] for t in sample["confirmed"]}
    answer = ask(reader, MY_TASKS)
    assert "承認済みの約束が2件" in answer["answer"] and "未確認の候補が8件" in answer["answer"]
    assert all(s["review"] == "accepted" for s in answer["sources"])


def test_one_request_and_three_near_term_quotes(harness, reader, backlog, monkeypatch):
    calls = []
    get = harness.client.get

    def counted(path, **kwargs):
        calls.append(path)
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", counted)
    mode = os.getenv("AGENTCH_PRIORITY_BENCHMARK")
    samples = []
    for i in range(31 if mode else 1):
        calls.clear()
        start = perf_counter()
        answer = ask(reader, MY_TASKS)
        if i:
            samples.append((perf_counter() - start) * 1000)
        assert calls == [PATH]
        missing = set(backlog[:3]) - {s["task_id"] for s in answer["sources"]}
        assert len(missing) == (3 if mode == "legacy" else 0)
    if samples:
        print(f"reads={len(calls)} missing={len(missing)}/3 median_ms={median(samples):.2f} "
              f"p95_ms={quantiles(samples, n=20, method='inclusive')[18]:.2f}")
