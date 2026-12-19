"""Follow a cited shopping plan across a day, without linking stores, people or separate facts."""

from __future__ import annotations

import os
from statistics import median, quantiles
from time import perf_counter

import pytest
from conftest import Harness, standard_wav, texts_script
from test_daily_memory import call
from test_daily_recall import TODAY, YESTERDAY, recall
from test_transcript_feed import _correct_segment, _erase_segment, _segment_ids, _transcribe

from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider

QUESTION = "ソラマード 牛乳 買いに行く"
PLAN = "ソラマートに牛乳を買いに行く。"
NO = "牛乳は売り切れで買えなかった。"
YES = "別の店で牛乳を買ってきたよ。"
BARE = "さっき買ったよ。"


@pytest.fixture
def day(harness):
    texts = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))

    def add(when, text):
        rid = harness.upload_ok(standard_wav(1840 + len(texts)), recorded_at=when)
        texts[rid] = [text]
        return rid

    # Upload out of order. Include exactly the same clock yesterday and an undated source.
    late = add("2026-12-01T11:00:00+09:00", YES)
    add("2026-12-01T08:00:00+09:00", "牛乳を買ったのは昨日のことです。")
    add("2026-12-01T09:15:00+09:00", "手袋を買ったよ。")
    add("2026-12-01T09:25:00+09:00", NO)
    plan = add(TODAY, PLAN)
    add("2026-12-01T10:30:00+09:00", "テレビで牛乳を買ったと言っていました。")
    add("2026-12-01T10:40:00+09:00", "別の買い物で豆乳を買った。")
    add("2026-12-01T11:30:00+09:00", BARE)
    add(YESTERDAY, "牛乳を買った。昨日の話です。")
    add(None, "牛乳を買いました。日付は不明です。")
    harness.drain(worker)
    return plan, late


@pytest.mark.parametrize("q", [QUESTION, "ソラマート 牛乳 買った", "ソラマード"])
def test_later_evidence_keeps_its_own_citations_and_uncertain_link(harness: Harness, day, q):
    plan, late = day
    results = recall(harness, q=q)["results"]
    assert [r["snippet"] for r in results] == [PLAN, NO, YES, BARE]
    assert [r["match"] for r in results[1:]] == ["later_item", "later_item", "later_unspecified"]
    assert results[0]["citation"]["recording_id"] == plan
    assert results[2]["citation"]["recording_id"] == late
    assert results[2]["recorded_at"] == "2026-12-01T02:00:00.000Z"
    assert results[2]["speaker"]["relation_to_owner"] == "unknown"
    assert len({r["citation"]["ref"] for r in results}) == 4
    assert recall(harness, q=q, recording_id=plan)["results"] == results[:1]
    assert not recall(harness, q=q, recording_id=late)["results"]
    first = recall(harness, q=q, limit=2)
    second = recall(harness, q=q, limit=2, offset=first["next_offset"])
    assert first["results"] + second["results"] == results
    assert second["next_offset"] is None


def test_saved_brief_and_live_read_agree_after_revising_the_plan_and_outcome(harness: Harness, day):
    plan, late = day
    server = McpServer(harness.client, harness.tokens["read"])
    brief = call(server, view="brief")
    topic = call(server, day=brief["day"], q=QUESTION)
    assert topic["retrieval"] == "saved" and len(topic["results"]) == 4
    assert topic["results"] == recall(harness, q=QUESTION)["results"]
    _correct_segment(harness, late, _segment_ids(harness, late)[0], "牛乳は結局買いませんでした。")
    revised = call(server, q=QUESTION)
    assert YES not in str(revised) and "買いませんでした" in str(revised)
    assert revised["results"][2]["transcript"]["evidence_ref"].endswith("/revisions/1")
    _erase_segment(harness, plan, _segment_ids(harness, plan)[0])
    assert not call(server, q=QUESTION)["results"]
    assert not recall(harness, q=QUESTION)["results"]


def test_overlapping_recording_order_does_not_decide_which_report_came_later(harness: Harness):
    # This recording starts first but its second chunk follows the plan in the other recording.
    _transcribe(harness, ["背景。", "牛乳を買った。"], seed=1870, recorded_at="2026-12-01T08:59:59.900+09:00")
    _transcribe(harness, [PLAN], seed=1871, recorded_at=TODAY)
    _transcribe(harness, ["牛乳を買いました。"], seed=1872, recorded_at=TODAY)
    results = recall(harness, q=QUESTION)["results"]
    assert {r["snippet"] for r in results} == {"牛乳を買った。", PLAN}
    assert next(r for r in results if r["match"] == "later_item")["snippet"] == "牛乳を買った。"


@pytest.mark.parametrize("report", ["買った。", "買えなかった。", "もう買ってきました。", "買わなかったよ。"])
def test_bare_outcome_is_a_lead_only_after_an_explicit_matching_plan(harness: Harness, report):
    _transcribe(harness, ["牛乳の話。ソラマートへ行く。"], seed=1880, recorded_at=TODAY)
    _transcribe(harness, [report], seed=1881, recorded_at="2026-12-01T10:00:00+09:00")
    assert not recall(harness, q=QUESTION)["results"]
    _transcribe(harness, [PLAN], seed=1882, recorded_at=TODAY)
    rows = recall(harness, q=QUESTION)["results"]
    assert [r["snippet"] for r in rows if r["match"] == "later_unspecified"] == [report]


@pytest.mark.parametrize("q", ["ソラマードで牛乳を買った？", "ソラマートへ牛乳を買いに行った?", "ソラマートで牛乳買った？"])
def test_natural_purchase_questions_without_word_spaces_keep_all_time_and_source_rules(harness, day, q):
    rows = recall(harness, q=q)
    assert [item["snippet"] for item in rows["results"]] == [PLAN, NO, YES, BARE]
    assert rows["terms"][:2] == [q[:5], "牛乳"]
    server = McpServer(harness.client, harness.tokens["read"])
    call(server, view="brief")
    saved = call(server, q=q)
    assert saved["retrieval"] == "saved" and saved["results"] == rows["results"]
    assert harness.search(q)["results"] == []


@pytest.mark.parametrize("non_plan", [
    "ソラマートに牛乳を買いに行く？", "ソラマートに牛乳を買いに行くのはやめた。",
    "動画でソラマートに牛乳を買いに行く。", "ソラマートの話。あとで牛乳を買いに行く。",
])
def test_a_question_abandoned_plan_or_playback_cannot_link_a_later_purchase(harness, non_plan):
    _transcribe(harness, [non_plan], seed=1890, recorded_at=TODAY)
    _transcribe(harness, [YES], seed=1891, recorded_at="2026-12-01T10:00:00+09:00")
    assert not any(hit["match"].startswith("later_") for hit in recall(harness, q=QUESTION)["results"])


@pytest.mark.parametrize("not_a_report", ["牛乳を買った？", "牛乳を買ったのかな。", "「牛乳を買った」と聞いた。"])
def test_quoted_and_interrogative_speech_are_not_linked_as_follow_up_reports(harness, not_a_report):
    _transcribe(harness, [PLAN], seed=1892, recorded_at=TODAY)
    _transcribe(harness, [not_a_report], seed=1893, recorded_at="2026-12-01T10:00:00+09:00")
    assert [r["snippet"] for r in recall(harness, q=QUESTION)["results"]] == [PLAN]


def test_only_a_fresh_text_scan_can_find_a_report_beyond_the_saved_excerpt(harness):
    _transcribe(harness, [PLAN], seed=1894, recorded_at=TODAY)
    long = "関連のない打ち合わせ。" * 90 + "牛乳は結局買いませんでした。"
    _transcribe(harness, [long], seed=1895, recorded_at="2026-12-01T10:00:00+09:00")
    server = McpServer(harness.client, harness.tokens["read"])
    assert call(server, view="brief")["results"][1]["snippet_truncated"]
    answer = call(server, q=QUESTION)
    assert answer["retrieval"] == "search"
    hit = answer["results"][1]
    assert hit["match"] == "later_item" and "買いませんでした" in hit["snippet"]
    assert hit["snippet"].strip("…") in long


def test_before_and_after_follow_up_reads(harness, day, monkeypatch):
    """Measure the same three quotes on the previous checkout and here. Count bare leads separately."""
    mode = os.environ.get("AGENTCH_RECALL_BENCHMARK")
    base = mode == "legacy"
    read = harness.client.get
    requests = []

    def record(path, **kwargs):
        if path == "/v1/recall":
            requests.append(kwargs["params"])
        return read(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", record)
    for cached in (False, True):
        server = McpServer(harness.client, harness.tokens["read"])
        if cached:
            call(server, view="brief")
        timings = []
        for _ in range(31 if mode else 1):
            requests.clear()
            start = perf_counter()
            response = call(server, q=QUESTION)
            timings.append((perf_counter() - start) * 1000)
            assert len(requests) == 1
            assert ("known_version" in requests[0]) == cached
            snippets = {s["snippet"] for s in response["results"]}
            missing = {PLAN, NO, YES} - snippets
            assert missing == ({NO, YES} if base else set())
            assert snippets <= {PLAN, NO, YES, BARE}
            assert (BARE in snippets) == (not base)
        if mode:
            samples = timings[1:]
            name = "saved" if cached else "live"
            print(f"{name}: reads=1 searches={int(not cached)} misses={len(missing)}/3 "
                  f"unspecified={int(BARE in snippets)} median_ms={median(samples):.2f} "
                  f"p95_ms={quantiles(samples, n=20, method='inclusive')[18]:.2f}")
