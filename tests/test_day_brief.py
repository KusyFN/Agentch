"""A short answer should cover the day, even if the morning alone fills the first page."""

from __future__ import annotations

import json
import os
from statistics import median, quantiles
from time import perf_counter

import pytest
from conftest import Harness, standard_wav, texts_script
from test_daily_memory import call
from test_daily_recall import PATH, TODAY, YESTERDAY, recall, shop
from test_transcript_feed import _correct_segment, _erase_segment, _transcribe

from agentch.daily_memory import DailyMemory, InvalidOverview
from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider


@pytest.fixture
def busy_day(harness: Harness):
    harness.clock.advance(hours=11)  # 23:00 JST, later than every synthetic recording.
    texts = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))

    def add(at, pair):
        rid = harness.upload_ok(standard_wav(2700 + len(texts)), recorded_at=at)
        texts[rid] = pair

    for minute in range(22):
        add(f"2026-12-01T06:{minute:02d}:00+09:00", [f"雑談です。{minute}", "そうですね。"])
    add("2026-12-01T09:00:00+09:00", ["ソラマートへ牛乳を買いに行く。", "北口から出よう。"])
    add("2026-12-01T13:00:00+09:00", ["打ち合わせで予算を決めた。", "お疲れさまでした。"])
    add("2026-12-01T20:05:00+09:00", ["牛乳はさっき買ったよ。", "そろそろ帰るね。"])
    add("2026-12-01T22:00:00+09:00", ["報告書を提出した。", "おやすみ。"])
    add(YESTERDAY, ["対象外、昨日の発言。"])
    add(None, ["対象外、日付不明。"])
    harness.drain(worker)
    return ["買いに行く", "予算を決めた", "買ったよ", "提出した"]


def test_brief_covers_late_reports_without_disguising_omissions(harness: Harness, busy_day):
    first = recall(harness)
    assert len(first["results"]) == 40 and first["next_offset"] == 40
    assert not any(word in str(first) for word in busy_day)
    brief = recall(harness, view="brief", limit=5)
    assert all(word in str(brief) for word in busy_day)
    assert brief["view"] == "brief" and len(brief["results"]) == 5
    assert brief["next_offset"] is None and brief["omitted_segments"] == 47
    assert brief["eligible_segments"] == 52
    assert "対象外" not in str(brief)
    starts = [item["spoken_within"]["start"] for item in brief["results"]]
    assert starts == sorted(starts)
    for item in brief["results"]:
        ref = item["citation"]
        original = harness.get(f"/v1/recordings/{ref['recording_id']}/segments/{ref['segment_id']}").json()
        assert original["segment"]["citation"] == ref
        assert original["segment"]["spoken_within"] == item["spoken_within"]
        assert item["recorded_at"] and item["snippet"] == original["segment"]["text"]
    assert recall(harness, view="brief", limit=1)["results"][0]["snippet"] == "報告書を提出した。"


def test_brief_cannot_validate_a_timeline_or_hide_missing_evidence(harness: Harness, busy_day):
    server = McpServer(harness.client, harness.tokens["read"])
    first = call(server, view="brief")
    assert first["omitted_segments"] == 12
    assert call(server, view="brief")["retrieval"] == "saved"
    assert call(server, q="雑談")["retrieval"] == "search"
    assert call(server, q="提出した")["retrieval"] == "search"
    assert not recall(harness, known_version=first["version"])["unchanged"]
    timeline = call(server)
    assert timeline["next_offset"] == 40 and timeline["version"] != first["version"]
    assert not recall(harness, view="brief", known_version=timeline["version"])["unchanged"]
    assert call(server, view="brief")["results"] == first["results"]


def test_complete_brief_can_answer_topic_then_forgets_revised_and_erased_claims(harness: Harness, shop: str):
    server = McpServer(harness.client, harness.tokens["read"])
    first = call(server, view="brief")
    assert first["eligible_segments"] == 2 and first["omitted_segments"] == 0
    assert [h["speaker"]["relation_to_owner"] for h in first["results"]] == ["self", "other"]
    scoped = call(server, recording_id=shop, view="brief")
    assert scoped["version"] != first["version"]
    result = call(server, q="買った")
    assert result["retrieval"] == "saved"
    assert result["results"] == recall(harness, q="買った")["results"]
    sid = first["results"][1]["citation"]["segment_id"]
    _correct_segment(harness, shop, sid, "結局買えなかった。")
    corrected = call(server, view="brief")
    assert "買ったよ" not in str(corrected)
    assert corrected["results"][1]["transcript"]["evidence_ref"].endswith("/revisions/1")
    _erase_segment(harness, shop, sid)
    assert "買えなかった" not in str(call(server, view="brief"))


def test_brief_excludes_midnight_uncertainty_and_rejects_unsupported_parameters(harness: Harness):
    _transcribe(harness, ["日付不明の境界", "翌日です。"], seed=2740, recorded_at="2026-11-30T23:59:57.500+09:00")
    today = recall(harness, view="brief")
    assert today["eligible_segments"] == today["ambiguous_segments"] == 1
    assert today["results"][0]["snippet"] == "翌日です。"
    assert recall(harness, view="brief", day="昨日")["results"] == []
    for params in [{"q": "翌日"}, {"offset": 1}, {"view": "invented"}]:
        assert harness.get(PATH, **{"view": "brief", **params}).status_code == 422
    assert harness.get(PATH, scope="ingest", view="brief").status_code == 403


def test_interleaved_brief_keeps_context_in_the_correct_recording(harness: Harness, shop: str):
    other = _transcribe(harness, ["無関係の発言。", "別件です。"], seed=2741, recorded_at=TODAY)
    server = McpServer(harness.client, harness.tokens["read"])
    assert [item["citation"]["recording_id"] for item in call(server, view="brief")["results"]] == [
        shop, other, shop, other,
    ]
    topic = call(server, q="ソラマート")
    assert topic["retrieval"] == "saved" and "omitted_segments" not in topic
    assert topic["results"] == recall(harness, q="ソラマート")["results"]
    assert [item["citation"]["recording_id"] for item in topic["results"]] == [shop, shop]


def test_partial_or_unsupported_brief_is_not_evidence(harness: Harness, shop: str):
    saved = {}
    memory = DailyMemory(saved)

    def fetch(params):
        return recall(harness, **params)

    with pytest.raises(InvalidOverview):
        memory.recall(lambda _: fetch({}), {"view": "brief"})
    first = memory.recall(fetch, {"view": "brief"})
    key = next(iter(saved))
    damaged = json.loads(saved[key])
    damaged["results"].pop()
    saved[key] = json.dumps(damaged)
    assert memory.recall(fetch, {"q": "ソラマート"})["retrieval"] == "search"
    assert not saved
    memory.recall(fetch, {"view": "brief"})
    with pytest.raises(InvalidOverview):
        memory.recall(lambda _: {"unchanged": True, "day": first["day"], "version": first["version"]},
                      {"view": "brief"})


def test_brief_prioritizes_an_outcome_over_playback_and_shows_a_late_refusal(harness: Harness):
    story = "牛乳を買いに行く。" + "途中の話です。" * 70 + "売り切れで買えなかった。"
    _transcribe(harness, [story, "動画で牛乳を買ったと言っていた。"], seed=2742, recorded_at=TODAY)
    server = McpServer(harness.client, harness.tokens["read"])
    brief = call(server, view="brief", limit=1)
    result, = brief["results"]
    assert brief["omitted_segments"] == 1
    assert "買いに行く" in result["snippet"] and "買えなかった" in result["related_snippet"]
    assert call(server, limit=1, q="動画")["retrieval"] == "search"


def test_empty_and_short_briefs_have_explicit_coverage_and_different_versions(harness: Harness, busy_day):
    two = recall(harness, view="brief", limit=2)
    assert [r["recorded_at"] for r in two["results"]] == [
        "2026-11-30T21:21:00.000Z", "2026-12-01T13:00:00.000Z",
    ]
    three = recall(harness, view="brief", limit=3, known_version=two["version"])
    assert not three["unchanged"] and three["omitted_segments"] == 49
    empty = recall(harness, view="brief", day="2026-11-28")
    assert empty["eligible_segments"] == empty["omitted_segments"] == 0
    assert empty["results"] == []


def test_busy_day_request_comparison(harness: Harness, busy_day, monkeypatch):
    """Compare one short answer with the previous first page and a full walk at the same page size."""
    benchmark = os.environ.get("AGENTCH_RECALL_BENCHMARK") == "all"
    server = McpServer(harness.client, harness.tokens["read"])
    requests = []
    get = harness.client.get

    def track(path, **kwargs):
        if path == PATH:
            requests.append(kwargs["params"])
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", track)
    for plan, reads, scans, misses in [("first", 1, 1, 4), ("walk", 2, 2, 0),
                                        ("brief", 1, 1, 0), ("saved", 1, 0, 0)]:
        if plan == "saved":
            call(server, view="brief")
        durations = []
        for _ in range(31 if benchmark else 1):
            requests.clear()
            start = perf_counter()
            if plan == "saved":
                result = call(server, view="brief")
                assert result["retrieval"] == "saved"
            else:
                result = recall(harness, **({"view": "brief"} if plan == "brief" else {}))
            snippets = [r["snippet"] for r in result["results"]]
            while plan == "walk" and result["next_offset"] is not None:
                result = recall(harness, day=result["day"], offset=result["next_offset"])
                snippets.extend(r["snippet"] for r in result["results"])
            durations.append((perf_counter() - start) * 1000)
            assert not any("対象外" in line for line in snippets)
            assert sum(word not in " ".join(snippets) for word in busy_day) == misses
            assert len(requests) == reads
            assert sum("known_version" not in params for params in requests) == scans
        if benchmark:
            samples = durations[1:]
            print(f"{plan}: reads={reads} searches={scans} misses={misses}/4 "
                  f"median_ms={median(samples):.2f} p95_ms={quantiles(samples, n=20, method='inclusive')[18]:.2f}")
