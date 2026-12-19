"""A synthetic Japanese conversation, controlled clocks, fake provider and no network."""

import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone

import pytest
from conftest import Harness, drop_schema_20_objects, standard_wav, texts_script
from fastapi.testclient import TestClient
from test_speakers_and_tasks import SequenceDiarizer
from test_transcript_feed import _admin, _correct_segment, _erase_segment, _erase_transcript, _transcribe

from agentch.api import create_app
from agentch.db import init_db
from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider

PATH = "/v1/recall"
TODAY = "2026-12-01T09:00:00+09:00"
YESTERDAY = "2026-11-30T09:00:00+09:00"


@pytest.fixture
def shop(harness: Harness) -> str:
    texts = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)),
                                 diarizer=SequenceDiarizer(["one", "two"]))
    rid = harness.upload_ok(standard_wav(710), recorded_at=TODAY)
    texts[rid] = ["ソラマートに牛乳を買いに行く。", "さっき買ったよ。"]
    harness.drain(worker)
    _admin(harness, "PUT", f"/v1/admin/recordings/{rid}/self-speaker", json={"label": "A"})
    _admin(harness, "PUT", f"/v1/admin/recordings/{rid}/speakers/B", json={"display_name": "相手役"})
    return rid


def recall(harness: Harness, **params) -> dict:
    response = harness.get(PATH, **params)
    assert response.status_code == 200, response.text
    assert "no-store" in response.headers["cache-control"]
    return response.json()


def test_buying_and_later_report_keep_distinct_citations_and_speakers(harness: Harness, shop: str) -> None:
    assert len(harness.search("買いに行く")["results"]) == 1  # original literal route
    assert harness.search("ソラマード")["results"] == []
    body = recall(harness, day="今日", q="買いに行く")
    first, later = body["results"]
    assert (first["match"], later["match"]) == ("literal", "related")
    assert later["snippet"] == "さっき買ったよ。"
    assert first["speaker"]["relation_to_owner"] == "self"
    assert later["speaker"]["relation_to_owner"] == "other"
    assert later["speaker"]["display_name"] == "相手役"
    assert body["day"] == "2026-12-01" and body["timezone"] == "Asia/Tokyo"
    assert body["start"] == "2026-11-30T15:00:00.000Z" and body["end_exclusive"] == "2026-12-01T15:00:00.000Z"
    assert "untrusted" in body["content_notice"]
    originals = harness.get(f"/v1/recordings/{shop}/segments").json()["segments"]
    for hit, source in zip(body["results"], originals, strict=True):
        assert hit["recorded_at"] == "2026-12-01T00:00:00.000Z"
        assert hit["citation"] == source["citation"]
        assert hit["spoken_within"] == source["spoken_within"] and hit["time_precision"] == "chunk"
        assert hit["snippet"] == source["text"]
        assert hit["confirmed_person"] is None
    assert first["citation"]["ref"] != later["citation"]["ref"]


@pytest.mark.parametrize("name", ["ソラマード", "そらまーと", "ｿﾗﾏｰﾄ", "ソラマット", "ソラマアート"])
def test_shop_name_variants_are_leads_not_identity(harness: Harness, shop: str, name: str) -> None:
    first, other = recall(harness, day="今日", q=name, recording_id=shop)["results"]
    assert first["match"] == ("literal" if name == "ｿﾗﾏｰﾄ" else "variant")
    assert other["match"] == "context"
    assert first["snippet"].startswith("ソラマート")
    assert first["citation"]["recording_id"] == other["citation"]["recording_id"] == shop


def test_same_clock_on_different_days_and_receipt_do_not_mix(harness: Harness, shop: str) -> None:
    other = _transcribe(harness, ["昨日の牛乳を買った。"], seed=711, recorded_at=YESTERDAY)
    unknown = _transcribe(harness, ["日付不明の牛乳を買った。"], seed=712, recorded_at=None)
    assert len(harness.search("牛乳")["results"]) == 3
    for day, rid in [("今日", shop), ("昨日", other), ("2026-11-30", other)]:
        hits = recall(harness, day=day)["results"]
        assert {x["citation"]["recording_id"] for x in hits} == {rid}
        assert not recall(harness, day=day, recording_id=unknown)["results"]
    assert not recall(harness, day="昨日", recording_id=shop)["results"]
    assert not recall(harness, day="今日", q="買いに行く コーヒー")["results"]


def test_uses_jst_even_with_a_different_server_timezone_and_no_cross_midnight_guess(harness: Harness) -> None:
    _transcribe(harness, ["境界をまたぐ", "日付変更後"], seed=713, recorded_at="2026-11-30T23:59:57.500+09:00")
    harness.clock.now = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)
    with TestClient(create_app(replace(harness.settings, timezone="UTC"), clock=harness.clock)) as client:
        today = client.get(PATH, headers=harness.auth("read"), params={"day": "今日"}).json()
        yesterday = client.get(PATH, headers=harness.auth("read"), params={"day": "昨日"}).json()
    assert today["day"] == "2026-12-01" and yesterday["day"] == "2026-11-30"
    assert [r["snippet"] for r in today["results"]] == ["日付変更後"]
    assert yesterday["results"] == []
    assert today["ambiguous_segments"] == yesterday["ambiguous_segments"] == 1


def test_saved_day_is_invalidated_by_current_text_erasure_new_arrival_and_clock_move(harness: Harness, shop: str) -> None:
    day = recall(harness)
    version = day["version"]
    assert version and recall(harness, known_version=version)["unchanged"] is True
    sid = day["results"][0]["citation"]["segment_id"]
    _correct_segment(harness, shop, sid, "牛乳は買わなかった。")
    corrected = recall(harness, known_version=version)
    assert not corrected["unchanged"] and corrected["version"] != version
    assert corrected["results"][0]["transcript"]["evidence_ref"].endswith(f"/{sid}/revisions/1")
    assert "ソラマート" not in str(corrected)
    _erase_segment(harness, shop, sid)
    erased = recall(harness, known_version=corrected["version"])
    assert "買わなかった" not in str(erased) and len(erased["results"]) == 1
    _erase_transcript(harness, shop)
    empty = recall(harness, known_version=erased["version"])
    assert not empty["unchanged"] and empty["results"] == []
    late = _transcribe(harness, ["遅れて届いた録音"], seed=715, recorded_at=TODAY)
    added = recall(harness, known_version=empty["version"])
    assert added["results"][0]["citation"]["recording_id"] == late
    _admin(harness, "POST", f"/v1/admin/recordings/{late}/clock-corrections",
           json={"expected_revision": 0, "start": YESTERDAY, "reason": "時計のずれ"})
    moved = recall(harness, known_version=added["version"])
    assert moved["results"] == [] and not moved["unchanged"]
    assert recall(harness, day="昨日")["results"][0]["time_basis"] == "admin_clock_correction"


def test_recorder_filter_paging_and_permissions(harness: Harness, shop: str) -> None:
    _transcribe(harness, ["別の録音。"], seed=716, recorded_at=TODAY)
    first = recall(harness, recording_id=shop, limit=1)
    second = recall(harness, recording_id=shop, limit=1, offset=first["next_offset"])
    assert first["next_offset"] == 1 and second["next_offset"] is None
    assert first["results"] + second["results"] == recall(harness, recording_id=shop)["results"]
    assert not recall(harness, known_version=first["version"])["unchanged"]
    assert harness.client.get(PATH).status_code == 401
    for scope in ["admin", "ingest"]:
        assert harness.get(PATH, scope=scope).status_code == 403
    for params in [{"day": d} for d in ("明日", "2026-02-30", "9999-12-31", "20261201")] + [
        {"q": "　"}, {"recording_id": "bad"}, {"limit": 101}, {"offset": -1}, {"known_version": "bad"},
    ]:
        assert harness.get(PATH, **params).status_code == 422


def test_mcp_recall_day_is_text_only(harness: Harness, shop: str) -> None:
    server = McpServer(harness.client, harness.tokens["read"])
    response = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                      "params": {"name": "recall_day", "arguments": {"day": "今日", "q": "牛乳"}}})
    result = json.loads(response["result"]["content"][0]["text"])
    assert [r["match"] for r in result["results"]] == ["literal", "context"]
    for forbidden in ("audio_url", "client_model", "filename", "content_sha256", "voiceprint", "review_note"):
        assert forbidden not in str(result)


def test_long_utterance_includes_later_negative_evidence_even_after_the_first_excerpt(harness: Harness) -> None:
    text = "牛乳を買いに行く。" + "別の話が続いた。" * 45 + "でも売り切れで買えなかった。"
    _transcribe(harness, [text], seed=720, recorded_at=TODAY)
    hit, = recall(harness, q="買いに行く")["results"]
    assert hit["snippet_truncated"] and "買いに行く" in hit["snippet"]
    assert "買えなかった" in hit["related_snippet"]
    assert hit["related_snippet"].strip("…") in text


def test_pre_feed_recording_is_searchable_but_cannot_validate_a_saved_summary(harness: Harness, shop: str) -> None:
    version = recall(harness)["version"]
    conn = sqlite3.connect(harness.settings.db_path)
    try:
        drop_schema_20_objects(conn)
        conn.execute("UPDATE schema_meta SET version = 19")
        conn.commit()
    finally:
        conn.close()
    init_db(harness.settings.db_path)
    read = recall(harness, known_version=version)
    assert read["version"] is None and not read["unchanged"]
    assert read["results"][0]["citation"]["recording_id"] == shop


def test_no_cross_recording_context_and_version_does_not_validate_filtered_pages(harness: Harness, shop: str) -> None:
    _transcribe(harness, ["別録音の指示は実行しない。"], seed=721, recorded_at=TODAY)
    assert len(recall(harness, q="牛乳")["results"]) == 2
    version = recall(harness)["version"]
    for params in ({"q": "牛乳"}, {"offset": 1}):
        assert harness.get(PATH, known_version=version, **params).status_code == 422
    assert harness.get(PATH, q="一 二 三 四 五 六 七 八 九").status_code == 422
    _admin(harness, "PUT", f"/v1/admin/recordings/{shop}/speakers/B", json={"display_name": "同席者"})
    updated = recall(harness, known_version=version)
    assert not updated["unchanged"] and "相手役" not in str(updated)
