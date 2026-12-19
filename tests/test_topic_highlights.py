"""The first answer to a topic should not stop at an early plan when there are later reports."""

import os
from statistics import median, quantiles
from time import perf_counter

import pytest
from conftest import standard_wav, texts_script
from conversation_fixture import record_turns
from test_daily_memory import call
from test_daily_recall import PATH, TODAY, recall
from test_japanese_answers import ask, reader
from test_purchase_follow_up import BARE, NO, PLAN, QUESTION, YES
from test_transcript_feed import _correct_segment, _segment_ids, _transcribe

from agentch.providers import FakeTranscriptionProvider

ASK = "今日ソラマードで牛乳買った？"


def _busy(harness, repeats):
    texts = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))

    def add(index, clock, lines):
        rid = harness.upload_ok(standard_wav(8800 + index), recorded_at=clock)
        texts[rid] = lines
        return rid

    add(0, TODAY, [PLAN])
    for index in range(repeats):
        add(index + 1, f"2026-12-01T10:{index:02}:00+09:00", ["ソラマートで牛乳を買う予定です。", "そうだね。"])
    add(41, "2026-12-01T11:10:00+09:00", [NO])
    final = add(42, "2026-12-01T11:20:00+09:00", [YES])
    add(43, "2026-12-01T11:30:00+09:00", [BARE])
    add(44, "2026-11-30T11:20:00+09:00", ["牛乳を買ったよ。昨日のことです。"])
    harness.drain(worker)
    return final


@pytest.mark.parametrize("repeats", [6, 21])
def test_a_short_topic_answer_preserves_early_and_late_evidence_in_one_read(
    harness, reader, monkeypatch, repeats,
):
    final = _busy(harness, repeats)
    full = recall(harness, q=QUESTION, limit=100)
    assert all(YES not in r["snippet"] for r in full["results"][:8])
    assert full["results"][-2]["snippet"] == YES
    call(reader, day="今日", view="brief")
    get = harness.client.get
    queries = []

    def count(path, **kwargs):
        if path == PATH:
            queries.append(kwargs["params"])
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", count)
    body = ask(reader, ASK)
    assert len(queries) == 1 and body["retrieval"] == ("saved" if repeats == 6 else "search")
    assert body["status"] == "partial" and "省略" in body["answer"]
    assert all(text in body["answer"] for text in [PLAN, NO, YES, BARE])
    assert len(body["sources"]) == 8 and "昨日のこと" not in str(body)
    assert any(s["recording_id"] == final and s["match"] == "later_item" for s in body["sources"])
    assert body["more"] == {"name": "recall_day", "arguments": {"day": "2026-12-01", "q": "ソラマードで牛乳買った?"}}
    assert not body["more"]["arguments"].get("offset")  # A sample is not the first page.


def test_highlights_are_consistent_between_live_and_complete_memory_and_never_repeat_old_evidence(harness, reader):
    rid = _busy(harness, 6)
    params = {"view": "highlights", "q": QUESTION, "limit": 5}
    live = recall(harness, **params)
    assert live["view"] == "highlights" and live["version"] is None
    assert (live["eligible_segments"], live["omitted_segments"], live["next_offset"]) == (16, 11, None)
    assert len({r["citation"]["ref"] for r in live["results"]}) == 5
    call(reader, view="brief")
    saved = call(reader, **params)
    assert saved == {**live, "retrieval": "saved"}
    _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "別件です。")
    updated = call(reader, **params)
    assert updated["retrieval"] == "search" and updated["view"] == "highlights"
    assert YES not in str(updated) and NO in str(updated)
    assert (updated["eligible_segments"], updated["omitted_segments"]) == (15, 10)


def test_single_recording_scope_and_an_ordinary_non_shopping_topic(harness, reader):
    first = _transcribe(harness, ["予算の相談を始めた。", "最初の案です。"], seed=8850, recorded_at=TODAY)
    _transcribe(harness, ["予算は午後に決まった。"], seed=8851, recorded_at="2026-12-01T11:30:00+09:00")
    params = {"view": "highlights", "q": "予算", "limit": 1}
    last = call(reader, **params)
    assert last["results"][0]["snippet"] == "予算は午後に決まった。"
    scoped = call(reader, **params, recording_id=first)
    assert scoped["results"][0]["snippet"] == "予算の相談を始めた。"
    assert scoped["omitted_segments"] == 1


@pytest.mark.parametrize("params", [{}, {"q": "予算", "offset": 1}, {"q": "予算", "known_version": "a" * 64}])
def test_highlights_require_a_topic_without_a_page_or_saved_overview_version(harness, params):
    assert harness.get(PATH, view="highlights", **params).status_code == 422


@pytest.mark.parametrize("q", ["ソラマートで牛乳買った？", "買いに行く"])
def test_a_result_beside_the_plan_survives_many_later_plans(harness, reader, q):
    _transcribe(harness, [PLAN, YES], seed=8852, recorded_at=TODAY)
    record_turns(harness, [PLAN] * 10, seed=8853, recorded_at="2026-12-01T11:30:00+09:00")
    params = {"q": q, "view": "highlights", "limit": 3}
    live = call(reader, **params)
    call(reader, view="brief")
    saved = call(reader, **params)
    assert saved == {**live, "retrieval": "saved"}
    assert live["eligible_segments"] == 12
    assert [r["snippet"] for r in live["results"]] == [PLAN, YES, PLAN]


def test_highlights_use_speech_time_even_when_an_overlapping_recording_loaded_first(harness):
    _transcribe(harness, ["冒頭。", "予算の結論。"], seed=8854, recorded_at="2026-12-01T08:59:59.900+09:00")
    _transcribe(harness, ["予算の相談。"], seed=8855, recorded_at=TODAY)
    result = recall(harness, view="highlights", limit=1, q="予算")
    assert result["results"][0]["snippet"] == "予算の結論。"
    assert result["omitted_segments"] == 2


def test_short_neighbor_is_kept_as_context_without_assigning_a_purchase(harness, reader):
    _transcribe(harness, [PLAN, BARE], seed=8856, recorded_at=TODAY)
    record_turns(harness, [PLAN] * 10, seed=8857, recorded_at="2026-12-01T11:30:00+09:00")
    params = {"q": QUESTION, "view": "highlights", "limit": 3}
    live = call(reader, **params)
    call(reader)
    assert call(reader, **params) == {**live, "retrieval": "saved"}
    assert live["eligible_segments"] == 12
    assert [(r["snippet"], r["match"]) for r in live["results"]][1] == (BARE, "context")


def test_large_unordered_input_keeps_only_a_bounded_set_of_highlights():
    from agentch.daily_recall import Match, TopicHighlights

    sampled = TopicHighlights(8, ["予算"])
    for n in range(20_000, 0, -1):
        sampled.consider(n, n, Match("literal"), "予算は検討中。")
    assert sampled.eligible == 20_000
    assert [hit.segment_id for hit in sampled.selected()] == [1, *range(19_994, 20_001)]


@pytest.mark.parametrize("repeats", [6, 21])
def test_compare_short_answers_before_and_after_highlights(harness, reader, monkeypatch, repeats):
    mode = os.environ.get("AGENTCH_HIGHLIGHT_BENCHMARK")
    _busy(harness, repeats)
    call(reader, day="今日", view="brief")
    get = harness.client.get
    queries = []

    def count(path, **kwargs):
        queries.append(kwargs["params"])
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", count)
    samples = []
    for _ in range(31 if mode else 1):
        queries.clear()
        start = perf_counter()
        body = ask(reader, ASK)
        samples.append((perf_counter() - start) * 1000)
        assert len(queries) == 1
        searches = int("known_version" not in queries[0])
        assert searches == int(repeats == 21)
        missing = {quote for quote in (PLAN, NO, YES) if quote not in body["answer"]}
        assert missing == ({NO, YES} if mode == "legacy" else set())
    if mode:
        print(f"hits={2 * repeats + 4} reads=1 searches={searches} misses={len(missing)}/3 "
              f"median_ms={median(samples[1:]):.2f} p95_ms={quantiles(samples[1:], n=20, method='inclusive')[18]:.2f}")
