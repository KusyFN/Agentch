"""Keep the year the speaker supplied and distinguish document dates from deadlines."""

from contextlib import closing
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest
from test_personal_tasks import mine
from test_reminder_preview import owner_task, run
from test_transcript_feed import _activate, feed

from agentch.db import connect
from agentch.task_extraction import DueReference, SegmentText, extract_task_candidates
from agentch.timeutil import to_ms


def due(sentence, trusted=True):
    start = to_ms(datetime(2026, 12, 1, 3, tzinfo=timezone.utc))
    reference = DueReference(start, trusted, ZoneInfo("Asia/Tokyo"))
    (task,) = extract_task_candidates([SegmentText(11, sentence, "A", 0, 5000)], reference)
    return task.due


@pytest.mark.parametrize(("phrase", "expected", "normalized"), [
    ("2028年2月29日", "2028-02-29", "2028年2月29日"),
    ("2027年12月2日", "2027-12-02", "2027年12月2日"),
    ("２０２６年１２月０３日", "2026-12-03", "2026年12月03日"),
    ("2027年 1月 9日", "2027-01-09", "2027年 1月 9日"),
    ("2027/1/9", "2027-01-09", "2027/1/9"),
    ("2027-01-09", "2027-01-09", "2027-01-09"),
])
@pytest.mark.parametrize("trusted", [True, False])
def test_stated_year_is_independent_of_the_recording_clock(phrase, expected, normalized, trusted):
    result = due(f"私が{phrase}までに送ります。", trusted)
    assert result.text == normalized and result.basis == "explicit_date"
    assert result.reference is None and result.date.isoformat() == expected


@pytest.mark.parametrize("phrase", ["2027年2月29日", "2026年13月2日", "2026年12月32日"])
def test_impossible_full_dates_do_not_become_month_day_or_relative_guesses(phrase):
    result = due(f"私が{phrase}までに提出します。")
    assert result.date is None and result.text == phrase and result.reference is None


@pytest.mark.parametrize(("text", "day"), [
    ("今日の会議の資料を明日までに送ります。", "2026-12-02"),
    ("2025年10月3日の資料を2026年12月2日までに再送します。", "2026-12-02"),
    ("2025-10-03の議事録を明後日までに送ります。", "2026-12-03"),
    ("明日までに2025年10月3日の資料を送ります。", "2026-12-02"),
    ("今日相談した件は明日までに提出します。", "2026-12-02"),
    ("2027年12月2日が締切で、今日送ります。", "2027-12-02"),
])
def test_choose_the_single_explicit_deadline_cue(text, day):
    result = due(text)
    assert result.date and result.date.isoformat() == day


@pytest.mark.parametrize("sentence", [
    "今日か明日に送ります。", "明日までか明後日までに提出します。",
    "2026年12月2日の議事録を送ります。", "今日の会議の資料を送ります。",
])
def test_ambiguous_deadlines_and_document_dates_do_not_trigger_a_date(sentence):
    assert due(sentence).date is None


def test_japanese_year_flows_into_cited_tasks_and_local_mock_receipts(harness, feed, tmp_path):
    token = _activate(harness)
    rid, task_id = owner_task(harness, text="私が2026年12月3日までに提出します。")
    _, inferred = owner_task(harness, seed=7590, text="私が12月3日までに送ります。")
    (task,) = mine(harness, task_id=task_id)["confirmed"]
    assert task["source"]["recording_id"] == rid and task["source"]["spoken_within"]["start"]
    assert task["due"]["date"] == "2026-12-03" and task["due"]["date_status"] == "trusted"
    (held,) = mine(harness, task_id=inferred)["confirmed"]
    assert held["due"]["date"] is None and held["reminder"] is None
    harness.clock.advance(hours=12)
    result = run(harness, feed, token, tmp_path)
    assert result.recorded == 1 and result.duplicates == 0


def test_previously_saved_topic_date_does_not_become_a_reminder_after_upgrade(harness, feed, tmp_path):
    token = _activate(harness)
    _, task_id = owner_task(harness, text="今日の会議の資料を明日までに送ります。")
    # Earlier versions took the first relative expression, which was the meeting date.
    with closing(connect(harness.settings.db_path)) as conn:
        conn.execute(
            "UPDATE task_candidates SET due_text='今日', due_date='2026-12-01' WHERE id=?", (task_id,),
        )
    (task,) = mine(harness, task_id=task_id)["confirmed"]
    assert task["due"]["date"] is None and task["due"]["withheld_reason"] == "expression_changed"
    assert task["reminder"] is None
    result = run(harness, feed, token, tmp_path)
    assert result.recorded == 0
    # The read gate must leave the stored task and the original review intact.
    with closing(connect(harness.settings.db_path)) as conn:
        saved = conn.execute(
            "SELECT due_text, due_date, review_state FROM task_candidates WHERE id=?", (task_id,),
        ).fetchone()
        assert tuple(saved) == ("今日", "2026-12-01", "accepted")
