"""Client-side time checks on generated Japanese quotes. No device, model or remote endpoint."""

from datetime import timedelta
import json

import httpx
import pytest
from test_daily_recall import PATH, shop
from test_japanese_answers import CONVERSATION, MY_TASKS, TODAY, ask, reader
from test_personal_tasks import mark, record

from agentch.answers import format_answer
from agentch.daily_memory import DailyMemory, InvalidOverview
from agentch.timeutil import iso_from_ms, parse_aware_timestamp, to_ms


def _shift(window):
    return {k: iso_from_ms(to_ms(parse_aware_timestamp(v) + timedelta(minutes=1))) for k, v in window.items()}


def _move_to_yesterday(item):
    for key in ("recorded_at", "spoken_at"):
        item[key] = item[key].replace("2026-12-01", "2026-11-30")
    for key, value in item["spoken_within"].items():
        item["spoken_within"][key] = value.replace("2026-12-01", "2026-11-30")


@pytest.mark.parametrize("question", [TODAY, CONVERSATION, MY_TASKS])
@pytest.mark.parametrize("fault", ["other_minute", "other_day", "wrong_anchor", "unknown_basis", "word_precision"])
def test_answer_never_quotes_inconsistent_recording_and_speech_times(harness, reader, monkeypatch, question, fault):
    rid = record(harness, "私が明日までに案内状を提出します。")
    mark(harness, rid)
    get = harness.client.get

    def damaged(path, **kwargs):
        response = get(path, **kwargs)
        page = response.json()
        if question == TODAY:
            item = clock = page["results"][0]
        elif question == CONVERSATION:
            item, clock = page["segments"][0], page
        else:
            item = clock = page["needs_review"][0]["source"]
        if fault == "other_minute":
            item["spoken_within"] = _shift(item["spoken_within"])
            item["spoken_at"] = item["spoken_within"]["start"]
        elif fault == "other_day":
            clock["recorded_at"] = "2026-11-30T00:00:00.000Z"
        elif fault == "wrong_anchor":
            item["spoken_at"] = item["spoken_within"]["end"]
        elif fault == "unknown_basis":
            item["time_basis"] = "unknown"
        else:
            item["time_precision"] = "word"
        return httpx.Response(200, json=page, request=response.request)

    monkeypatch.setattr(harness.client, "get", damaged)
    context = {"recording_id": rid} if question == CONVERSATION else {}
    assert "案内状" not in ask(reader, question, error=True, **context)


@pytest.mark.parametrize("field", ["window", "ref", "offset", "day", "same_time_yesterday", "superseded"])
def test_damaged_private_copy_forces_a_live_read_before_reusing_any_quote(harness, shop, field):
    saved = {}
    memory = DailyMemory(saved)
    calls = []

    def read(params):
        calls.append(params)
        return harness.get(PATH, **params).json()

    fresh = memory.recall(read, {"view": "brief"})
    key, = saved
    damaged = json.loads(saved[key])
    item = damaged["results"][0]
    if field == "window":
        item["spoken_within"] = _shift(item["spoken_within"])
        item["spoken_at"] = item["spoken_within"]["start"]
    elif field == "ref":
        item["citation"]["ref"] = damaged["results"][1]["citation"]["ref"]
    elif field == "offset":
        cite = item["citation"]
        cite["end_ms"] += 1
        cite["ref"] = f"agentch:{shop}/segments/{cite['segment_id']}@{cite['start_ms']}-{cite['end_ms']}ms"
    elif field == "same_time_yesterday":
        _move_to_yesterday(item)
    elif field == "superseded":
        item["transcript"]["superseded"] = True
    else:
        item["recorded_at"] = "2026-11-30T00:00:00.000Z"
    saved[key] = json.dumps(damaged)
    assert memory.recall(read, {"view": "brief"}) == fresh
    assert calls == [{"view": "brief"}] * 2


def test_answer_retains_time_basis_and_distinguishes_a_chunk_from_the_utterance(reader, shop):
    body = ask(reader, TODAY)
    assert all(s["time_basis"] == "device_recorded_at" and s["time_precision"] == "chunk"
               for s in body["sources"])
    assert "発言区間（文字起こし単位）" in format_answer(body)


def test_unknown_recording_clock_keeps_offsets_without_an_absolute_time(reader, harness):
    rid = record(harness, "予定を確認した。", recorded_at=None)
    body = ask(reader, CONVERSATION, recording_id=rid)
    source, = body["sources"]
    assert source["time_basis"] == "unknown" and source["time_precision"] == "chunk"
    assert source["spoken_within"] == {"start": None, "end": None}
    assert "時刻不明" in format_answer(body) and "2026-" not in format_answer(body)


def test_live_recall_rejects_a_coherent_citation_from_the_same_time_on_the_previous_day(harness, shop):
    def fetch(params):
        body = harness.get(PATH, **params).json()
        _move_to_yesterday(body["results"][0])
        return body

    saved = {}
    with pytest.raises(InvalidOverview):
        DailyMemory(saved).recall(fetch, {"day": "今日"})
    assert saved == {}


@pytest.mark.parametrize("scope", [{"day": "2026-11-30"}, {"recording_id": "rec_" + "b" * 32}])
def test_citations_must_belong_to_the_explicit_day_and_recording_even_if_the_server_ignores_a_filter(
    harness, shop, scope,
):
    saved = {}
    with pytest.raises(InvalidOverview):
        DailyMemory(saved).recall(lambda _: harness.get(PATH, day="今日").json(), scope)
    assert saved == {}


@pytest.mark.parametrize("field", ["version", "history_version", "evidence_ref"])
def test_inconsistent_correction_never_becomes_a_current_quote(harness, shop, field):
    from test_transcript_feed import _correct_segment, _segment_ids

    _correct_segment(harness, shop, _segment_ids(harness, shop)[0], "買わなかった。")
    page = harness.get(PATH, day="今日").json()
    transcript = page["results"][0]["transcript"]
    assert transcript["version"] == transcript["history_version"] == 1
    transcript[field] = transcript["evidence_ref"].removesuffix("/1") + "/2" if field == "evidence_ref" else 2
    with pytest.raises(InvalidOverview):
        DailyMemory().recall(lambda _: page, {"day": "今日"})


def test_shorter_segment_inside_a_larger_chunk_keeps_both_original_offsets(harness, shop):
    from agentch.quote_source import checked_source

    item = harness.get(PATH).json()["results"][0]
    cite = item["citation"]
    cite["start_ms"] += 1
    cite["end_ms"] -= 1
    cite["ref"] = f"agentch:{shop}/segments/{cite['segment_id']}@{cite['start_ms']}-{cite['end_ms']}ms"
    result = checked_source(cite, item["recorded_at"], item, None)
    assert result["start_ms"] == cite["start_ms"] and result["end_ms"] == cite["end_ms"]
    assert result["spoken_within"] == item["spoken_within"]
