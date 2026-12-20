"""Busy Japanese days with more active hours than the first answer can quote."""

import os
from statistics import median, quantiles
from time import perf_counter

import pytest
from conftest import standard_wav, texts_script
from test_daily_recall import PATH, recall
from test_japanese_answers import TODAY, ask, reader
from test_transcript_feed import _correct_segment, _erase_segment, _segment_ids

from agentch.day_brief import DayBrief
from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider

ACTIVITIES = {
    6: "ソラマートへ牛乳を買いに行く。",
    8: "牛乳は売り切れで買えなかった。",
    11: "打ち合わせで予算を決めた。",
    13: "予約を金曜に変更した。",
    16: "報告書を提出した。",
    21: "夕方に牛乳を買ったよ。",
}
PLAYBACK = "動画で宇宙船を買ったと言っていた。"


@pytest.fixture
def long_day(harness):
    harness.clock.advance(hours=11)
    texts = {}
    recordings = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    for hour in range(5, 23):
        rid = harness.upload_ok(standard_wav(4300 + hour), recorded_at=f"2026-12-01T{hour:02d}:00:00+09:00")
        recordings[hour] = rid
        texts[rid] = [ACTIVITIES.get(hour, PLAYBACK if hour == 15 else f"雑談の続きです。{hour}時。")]
    harness.drain(worker)
    return recordings


def test_short_brief_includes_the_plan_failed_attempt_and_later_report(harness, long_day):
    page = recall(harness, view="brief", limit=8)
    assert page["omitted_segments"] == 10 and page["eligible_segments"] == 18
    assert [r["citation"]["recording_id"] for r in page["results"]] == [
        long_day[h] for h in [5, *ACTIVITIES, 22]
    ]
    assert PLAYBACK not in str(page)


def test_corrected_and_erased_activities_invalidate_the_first_answer(reader, harness, long_day):
    first = ask(reader, TODAY)
    assert ACTIVITIES[16] in first["answer"] and ACTIVITIES[21] in first["answer"]
    rid = long_day[16]
    _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "報告書の提出を延期した。")
    rid = long_day[21]
    _erase_segment(harness, rid, _segment_ids(harness, rid)[0])
    changed = ask(reader, TODAY)
    assert "提出を延期した" in changed["answer"] and "訂正済み" in changed["answer"]
    assert ACTIVITIES[16] not in str(changed) and ACTIVITIES[21] not in str(changed)
    assert "買えなかった" in changed["answer"] and changed["retrieval"] == "overview"


@pytest.mark.parametrize("saved", [False, True])
def test_first_eight_activity_quotes_on_an_eighteen_hour_day(reader, harness, long_day, monkeypatch, saved):
    calls = []
    get = harness.client.get

    def track(path, **kwargs):
        assert path == PATH
        calls.append(kwargs["params"])
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", track)
    if saved:
        ask(reader, TODAY)
    samples = []
    benchmark = os.environ.get("AGENTCH_RECALL_BENCHMARK") == "all"
    for _ in range(31 if benchmark else 1):
        if not saved:
            reader = McpServer(harness.client, harness.tokens["read"])
        calls.clear()
        start = perf_counter()
        result = ask(reader, TODAY)
        samples.append(1000 * (perf_counter() - start))
        assert len(calls) == 1 and ("known_version" in calls[0]) == saved
        assert result["status"] == "partial" and len(result["sources"]) == 8
        assert result["more"] == {"name": "recall_day", "arguments": {"day": "2026-12-01"}}
        assert "10区間を省略" in result["answer"]
    misses = sum(line not in result["answer"] for line in ACTIVITIES.values())
    if benchmark:
        samples = samples[1:]
        print(f"saved={saved} reads=1 searches={int(not saved)} misses={misses}/6 "
              f"median_ms={median(samples):.2f} p95_ms={quantiles(samples, n=20, method='inclusive')[18]:.2f}")
    assert misses == 0
    assert PLAYBACK not in result["answer"]
    for n, hour in enumerate([5, *ACTIVITIES, 22]):
        assert result["sources"][n]["recording_id"] == long_day[hour]


@pytest.mark.parametrize("limit", [1, 2, 4, 8])
def test_edge_playback_does_not_displace_an_ordinary_hour(limit):
    brief = DayBrief(0, limit)
    for hour in range(10):
        text = PLAYBACK if hour in {0, 9} else "打ち合わせで決めた。"
        brief.consider_quote(hour + 1, hour * 3600000, text, is_self=False)
    selected = brief.selected_ids()
    assert len(selected) == len(set(selected)) == limit
    assert 1 not in selected and 10 not in selected
    assert selected[-1] == 9
    if limit >= 2:
        assert selected[0] == 2


def test_selection_upgrade_refreshes_only_briefs_and_keeps_timeline_versions(harness):
    # Public response versions from the empty synthetic archive before activity ranking.
    old_brief = "d545e63d752667ea44fa7c381124bf78e633e753d363ebea16a005e71f4a7cfd"
    old_timeline = "aeeeb3740b728b7b08f41eb33222649c650b579f455808827aaeb6d6d3b196ac"
    refreshed = recall(harness, view="brief", limit=8, known_version=old_brief)
    assert not refreshed["unchanged"] and refreshed["version"] != old_brief
    assert recall(harness, limit=8, known_version=old_timeline)["unchanged"]


@pytest.mark.parametrize("line", ["静かな朝です。", PLAYBACK])
def test_equal_priorities_still_span_the_day_in_recording_order(line):
    brief = DayBrief(0, 4)
    for hour in reversed(range(10)):
        brief.consider_quote(hour + 1, hour * 3600000, line, is_self=False)
    assert brief.selected_ids() == [1, 4, 7, 10]


def test_owner_breaks_an_activity_tie_without_promoting_generic_speech():
    brief = DayBrief(0, 3)
    for hour in range(5):
        text = "会場を予約した。" if hour in (1, 2) else "そうですね。"
        brief.consider_quote(hour + 1, hour * 3600000, text, is_self=hour in (1, 3))
    assert brief.selected_ids() == [1, 2, 5]


def test_every_limit_returns_enough_unique_quotes_across_partial_rounds():
    for limit in range(1, 101):
        sample = DayBrief(0, limit)
        for hour in reversed(range(24)):
            for index, text in enumerate([PLAYBACK, "そうですね。", "会場を予約した。"]):
                sample.consider_quote(hour * 3 + index + 1, hour * 3600000 + index, text, is_self=hour % 2 == 0)
        ids = sample.selected_ids()
        assert len(ids) == min(72, limit) and ids == sorted(set(ids))
        if limit >= 24:
            assert all(sid in ids for sid in range(3, 73, 3))
