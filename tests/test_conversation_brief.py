"""Show speakers who joined later without fabricating an identity, clock or completion."""

import os
from statistics import median, quantiles
from time import perf_counter

import httpx
import pytest
from conversation_fixture import record_turns
from test_confirmed_people import _create, _link
from test_daily_memory import call
from test_daily_recall import PATH, TODAY
from test_japanese_answers import CONVERSATION, ask, reader
from test_personal_tasks import mark
from test_retention import _audio_files, _purge
from test_speakers_and_tasks import _assign
from test_transcript_feed import _correct_segment, _erase_segment, _segment_ids, _transcribe

OPENING = "予算の案を比べます。"
ALTERNATIVE = "私の案は日程の変更です。"
CAUTION = "午後は会場が空きません。"
DECISION = "午前に変更すると決めました。"
LAST = "ではこれで終わります。"


def discussion(harness, *, recorded_at=TODAY, n=28):
    texts = [OPENING, *[f"検討中の項目その{i}。" for i in range(n - 5)], ALTERNATIVE, CAUTION, DECISION, LAST]
    speakers = ["a"] * (n - 4) + ["b", "c", "b", "a"]
    rid = record_turns(harness, texts, recorded_at=recorded_at, seed=9400, speakers=speakers)
    mark(harness, rid)
    assert _link(harness, rid, "B", _create(harness, "進行役")["person_id"]).status_code == 200
    return rid


@pytest.mark.parametrize("dated", [False, True])
def test_short_recording_answer_includes_later_speakers_and_returns_to_the_full_timeline(harness, reader, dated):
    rid = discussion(harness)
    args = {"recording_id": rid, **({"day": "今日"} if dated else {})}
    body = ask(reader, CONVERSATION, **args)
    assert body["status"] == "partial" and "20区間" in body["answer"]
    assert len(body["sources"]) == 8
    assert all(text in body["answer"] for text in (OPENING, ALTERNATIVE, CAUTION, DECISION, LAST))
    labels = {s["speaker"]["label"] for s in body["sources"]}
    assert labels == {"A", "B", "C"}
    assert "録音者本人" in body["answer"] and "進行役" in body["answer"] and "話者C" in body["answer"]
    assert [s["start_ms"] for s in body["sources"]] == sorted({s["start_ms"] for s in body["sources"]})
    expected = {"recording_id": rid, **({"day": "2026-12-01"} if dated else {"include_evidence": True})}
    assert body["more"] == {"name": "recall_day" if dated else "get_transcript", "arguments": expected}


@pytest.mark.parametrize("size", [28, 54])
def test_complete_saved_day_can_supply_a_scoped_conversation_and_never_a_different_recording(
    harness, reader, size, monkeypatch,
):
    rid = discussion(harness, n=size)
    _transcribe(harness, ["別会議の話。"], seed=9401, recorded_at=TODAY)
    params = {"recording_id": rid, "day": "今日", "view": "conversation", "limit": 8}
    live = call(reader, **params)
    call(reader, day="今日", view="brief")
    requests = []
    get = harness.client.get

    def track(path, **kwargs):
        requests.append((path, kwargs["params"]))
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", track)
    again = call(reader, **params)
    assert len(requests) == 1
    assert ("known_version" in requests[0][1]) == (size == 28)
    assert again == {**live, "retrieval": "saved" if size == 28 else "overview"}
    assert (again["eligible_segments"], again["omitted_segments"], again["next_offset"]) == (size, size - 8, None)
    assert all(item["citation"]["recording_id"] == rid for item in again["results"])
    assert "別会議" not in str(again)
    _correct_segment(harness, rid, _segment_ids(harness, rid)[-2], "午後に変更すると決めました。")
    current = ask(reader, CONVERSATION, day="今日", recording_id=rid)
    assert "午後に変更" in current["answer"] and DECISION not in str(current)
    assert any(s["evidence_ref"] for s in current["sources"])
    _erase_segment(harness, rid, _segment_ids(harness, rid)[-2])
    assert "午後に変更" not in str(ask(reader, CONVERSATION, day="今日", recording_id=rid))


def test_unknown_speakers_and_clock_stay_unknown_and_the_default_page_is_unchanged(harness, reader):
    rid = record_turns(harness, [f"発言{i}。" for i in range(19)], recorded_at=None, seed=9402)
    path = f"/v1/recordings/{rid}/segments"
    first = harness.get(path, limit=2).json()
    assert first["next_offset"] == 2 and "view" not in first
    body = ask(reader, CONVERSATION, recording_id=rid)
    assert "発言0。" in body["answer"] and "発言18。" in body["answer"]
    assert "時刻不明" in body["answer"] and "話者不明" in body["answer"]
    assert "2026-" not in str(body) and all(s["speaker"]["label"] is None for s in body["sources"])
    assert not ask(reader, CONVERSATION, day="今日", recording_id=rid)["sources"]
    assert harness.get(path, view="conversation", offset=1).status_code == 422
    assert harness.get(path, view="conversation", scope="ingest").status_code == 403


def test_scoped_brief_is_also_reusable_for_the_exact_recording(harness, reader):
    rid = discussion(harness)
    call(reader, view="brief", recording_id=rid)
    answer = ask(reader, CONVERSATION, day="今日", recording_id=rid)
    assert answer["retrieval"] == "saved"
    assert DECISION in answer["answer"]


def test_conversation_must_be_one_recording_and_cannot_broaden_to_a_day_or_use_a_page_version(harness):
    rid = discussion(harness)
    for params in [{}, {"recording_id": rid, "q": "午後"}, {"recording_id": rid, "offset": 1},
                   {"recording_id": rid, "known_version": "a" * 64}]:
        assert harness.get(PATH, view="conversation", **params).status_code == 422


def test_a_scoped_conversation_drops_a_chunk_crossing_midnight_even_with_a_complete_brief(harness, reader):
    rid = record_turns(harness, ["昨夜の発言。", "今日の発言。"], seed=9403,
                       recorded_at="2026-11-30T23:59:57.500+09:00")
    call(reader, day="今日", view="brief")
    result = ask(reader, CONVERSATION, recording_id=rid, day="今日")
    assert "今日の発言" in result["answer"] and "昨夜の発言" not in str(result)
    assert "日付をまたぐ1区間" in result["answer"]


def test_reassignment_and_ten_day_purge_keep_current_speakers_and_the_same_citations(harness, reader):
    rid = discussion(harness)
    params = {"day": "2026-12-01", "recording_id": rid}
    call(reader, view="brief")
    before = ask(reader, CONVERSATION, **params)
    assert before["retrieval"] == "saved" and "話者C" in before["answer"]
    assert _assign(harness, rid, _segment_ids(harness, rid)[-3], None).status_code == 200
    revised = ask(reader, CONVERSATION, **params)
    assert "話者C" not in str(revised) and "話者不明" in revised["answer"]
    assert CAUTION in revised["answer"] and "進行役" in revised["answer"]
    assert len(_audio_files(harness)) == 3
    harness.clock.advance(days=10)
    assert _purge(harness)["files_deleted"] == 3 and _audio_files(harness) == []
    for scope in (params, {"recording_id": rid}):
        result = ask(reader, CONVERSATION, **scope)
        assert "話者C" not in result["answer"] and CAUTION in result["answer"]
        assert [s["ref"] for s in result["sources"]] == [s["ref"] for s in revised["sources"]]


@pytest.mark.parametrize("dated", [True, False])
@pytest.mark.parametrize("fault", ["old_api", "too_many", "repeat", "wrong_count"])
def test_no_conversation_answer_from_an_invalid_sample(harness, reader, dated, fault, monkeypatch):
    rid = discussion(harness)
    get = harness.client.get

    def tamper(path, **kwargs):
        key = "results" if dated else "segments"
        params = kwargs["params"]
        if fault == "old_api":
            params.pop("view")
            return get(path, **kwargs)
        if fault == "too_many":
            params["limit"] = 12
        response = get(path, **kwargs)
        payload = response.json()
        if fault == "repeat":
            payload[key][-1] = payload[key][0]
        if fault == "wrong_count":
            payload["omitted_segments"] += 1
        return httpx.Response(200, json=payload, request=response.request)

    monkeypatch.setattr(harness.client, "get", tamper)
    scope = {"day": "今日"} if dated else {}
    assert OPENING not in ask(reader, CONVERSATION, error=True, recording_id=rid, **scope)


def test_a_very_long_conversation_spreads_a_small_sample_across_the_recording():
    from agentch.day_brief import ConversationBrief

    sample = ConversationBrief(8)
    for n in range(100_000):
        sample.consider(n + 1, None, "途中の発言。" if n != 52_824 else "日程を決めた。")
    chosen = sample.selected_ids()
    assert len(chosen) == 8 and chosen == sorted(set(chosen))
    assert chosen[0] == 1 and chosen[-1] == 100_000 and 52_825 in chosen
    assert all(b - a < 35_000 for a, b in zip(chosen, chosen[1:]))


def test_closing_words_by_the_same_speaker_do_not_displace_an_earlier_decision(harness, reader):
    texts = [OPENING, *[f"項目その{i}。" for i in range(29)]]
    texts[14] = DECISION
    texts[-1] = LAST
    rid = record_turns(harness, texts, recorded_at=TODAY, seed=9404, speakers=["a"] * 30)
    answer = ask(reader, CONVERSATION, recording_id=rid)
    assert all(q in answer["answer"] for q in (OPENING, DECISION, LAST))


def test_compare_first_recording_answer(harness, reader, monkeypatch):
    rid = discussion(harness)
    mode = os.environ.get("AGENTCH_CONVERSATION_BENCHMARK")
    calls = []
    get = harness.client.get

    def track(path, **kwargs):
        calls.append(path)
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", track)
    samples = []
    for _ in range(31 if mode else 1):
        calls.clear()
        start = perf_counter()
        answer = ask(reader, CONVERSATION, recording_id=rid)
        samples.append((perf_counter() - start) * 1000)
        assert calls == [f"/v1/recordings/{rid}/segments"]
        missing = {q for q in [OPENING, ALTERNATIVE, CAUTION, DECISION, LAST] if q not in answer["answer"]}
        assert missing == ({ALTERNATIVE, CAUTION, DECISION, LAST} if mode == "legacy" else set())
    if mode:
        print(f"reads=1 searches=0 misses={len(missing)}/5 median_ms={median(samples[1:]):.2f} "
              f"p95_ms={quantiles(samples[1:], n=20, method='inclusive')[18]:.2f}")
