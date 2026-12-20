"""Public Japanese questions against synthetic evidence. No model, notifications or real recordings."""

import json

import httpx
import pytest
from test_confirmed_people import _create, _link
from test_daily_recall import YESTERDAY, shop
from test_day_brief import busy_day
from test_feed_reader import _copy_archive
from test_personal_tasks import accept, mark, mine, record
from test_purchase_follow_up import BARE, NO, PLAN, YES, day
from test_saved_briefs import example, server
from test_transcript_feed import _correct_segment, _erase_transcript, _segment_ids, _transcribe, feed

from agentch.cli import main
from agentch.mcp_server import McpServer

TODAY = "今日何をした？"
CONVERSATION = "あの会話で誰が何を言った？"
MY_TASKS = "自分がやることは？"


def ask(reader, question, *, error=False, **context):
    reply = reader.handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "answer_question", "arguments": {"question": question, **context}},
    })
    result = reply["result"]
    assert result["isError"] is error, result
    text = result["content"][0]["text"]
    if error:
        return text
    answer = json.loads(text)
    assert "untrusted" in answer["content_notice"]
    for number, source in enumerate(answer["sources"], 1):
        assert f"［{number}］" in answer["answer"]
        assert source["ref"].startswith(f"agentch:{source['recording_id']}/segments/{source['segment_id']}@")
        assert source["end_ms"] > source["start_ms"] >= 0
        assert "recorded_at" in source and set(source["spoken_within"]) == {"start", "end"}
    return answer


@pytest.fixture
def reader(harness):
    return McpServer(harness.client, harness.tokens["read"])


def test_day_and_topic_answers_reuse_only_the_requested_verified_day(reader, harness, shop, monkeypatch):
    _transcribe(harness, ["昨日だけの用事です。"], seed=1809, recorded_at=YESTERDAY)
    calls = []
    get = harness.client.get

    def count(path, **kwargs):
        calls.append((path, kwargs["params"]))
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", count)
    today = ask(reader, TODAY)
    assert today["day"] == "2026-12-01" and "日本時間" in today["answer"]
    assert today["status"] == "answered" and today["retrieval"] == "overview"
    assert "昨日だけ" not in str(today)
    assert "録音者本人" in today["answer"] and "相手役" in today["answer"]
    assert "09:00" in today["answer"] and "買いに行く" in today["answer"] and "買ったよ" in today["answer"]
    assert all(s["recording_id"] == shop for s in today["sources"])
    assert today["sources"][0]["recorded_at"] == "2026-12-01T00:00:00.000Z"
    topic = ask(reader, "今日、ソラマードで牛乳買った？")
    assert topic["retrieval"] == "saved" and "買ったよ" in topic["answer"]
    yesterday = ask(reader, "昨日は何した？")
    assert yesterday["day"] == "2026-11-30" and "昨日だけ" in yesterday["answer"]
    assert "牛乳" not in str(yesterday)
    assert [p for p, _ in calls] == ["/v1/recall"] * 3
    assert "known_version" in calls[1][1] and "q" not in calls[1][1]


def test_shopping_reports_do_not_become_proof_of_a_store_or_actor(reader, day):
    answer = ask(reader, "今日ソラマードで牛乳買った？")
    assert all(text in answer["answer"] for text in (PLAN, NO, YES, BARE))
    assert [s["match"] for s in answer["sources"]][1:] == ["later_item", "later_item", "later_unspecified"]
    assert "品物は不明" in answer["answer"] and "話者不明" in answer["answer"]
    assert "購入先" in answer["answer"] and "録音者本人" not in answer["answer"]
    assert "昨日の話" not in str(answer) and "動画" not in str(answer)


def test_brief_preserves_late_facts_and_points_to_the_full_day(reader, busy_day):
    answer = ask(reader, TODAY)
    assert answer["status"] == "partial" and len(answer["sources"]) <= 8
    assert all(term in answer["answer"] for term in busy_day)
    assert "対象外" not in str(answer) and "省略" in answer["answer"]
    assert answer["more"] == {"name": "recall_day", "arguments": {"day": "2026-12-01"}}
    assert "予算を決めた" in ask(reader, CONVERSATION, day="今日", topic="予算")["answer"]


def test_a_recording_is_never_guessed_and_no_date_is_invented(reader, harness, shop):
    other = record(harness, "日付不明の会話です。", "別の声です。", recorded_at=None)
    unknown = ask(reader, CONVERSATION)
    assert unknown["status"] == "needs_context" and unknown["sources"] == []
    assert "録音ID" in unknown["answer"] and "牛乳" not in str(unknown)
    answer = ask(reader, CONVERSATION, recording_id=other)
    assert "日付不明" in answer["answer"] and "時刻不明" in answer["answer"]
    assert "2026-" not in str(answer) and "牛乳" not in str(answer)
    assert all(s["recorded_at"] is None and s["spoken_within"]["start"] is None for s in answer["sources"])
    dated = ask(reader, CONVERSATION, day="今日", recording_id=other)
    assert dated["status"] == "no_evidence" and not dated["sources"]


def test_recording_answer_distinguishes_confirmed_people_from_local_slots_and_revisions(reader, harness, shop):
    person_id = _create(harness, "確認役")["person_id"]
    assert _link(harness, shop, "B", person_id).status_code == 200
    answer = ask(reader, CONVERSATION, recording_id=shop)
    assert "確認役" in answer["answer"] and "録音者本人" in answer["answer"]
    assert answer["sources"][1]["confirmed_person"]["person_id"] == person_id
    assert answer["sources"][0]["confirmed_person"] is None
    assert answer["sources"][1]["speaker"]["label"] == "B"
    assert "買ったよ" in answer["answer"]
    sid = _segment_ids(harness, shop)[1]
    _correct_segment(harness, shop, sid, "買えませんでした。")
    corrected = ask(reader, CONVERSATION, recording_id=shop)
    assert "買ったよ" not in str(corrected) and "買えませんでした" in corrected["answer"]
    assert corrected["sources"][1]["evidence_ref"] == f"agentch:{shop}/segments/{sid}/revisions/1"
    assert "訂正" in corrected["answer"]
    _erase_transcript(harness, shop)
    assert not ask(reader, CONVERSATION, recording_id=shop)["sources"]


def test_tasks_keep_review_state_dates_actors_and_quotes_separate(reader, harness):
    rid = record(harness, "私が明日までに回覧票を提出します。私が備品を確認します。", "私が今夜連絡します。")
    mark(harness, rid)
    task, pending = mine(harness)["needs_review"]
    accept(harness, task["task_id"])
    other = record(harness, "動画では私が明日までに注文します。", seed=8582)
    mark(harness, other)
    body = ask(reader, MY_TASKS)
    assert "承認済み" in body["answer"] and "未確認" in body["answer"]
    assert "回覧票" in body["answer"] and "備品" in body["answer"] and "2026-12-02" in body["answer"]
    assert "連絡" not in str(body) and "注文" not in str(body)
    assert [s["task_id"] for s in body["sources"]] == [task["task_id"], pending["task_id"]]
    _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "訂正します。")
    assert ask(reader, MY_TASKS)["status"] == "no_evidence"


@pytest.mark.parametrize("question, context", [
    (MY_TASKS, {"day": "今日"}), ("昨日何した？", {"day": "今日"}), (CONVERSATION, {"recording_id": "../admin"}),
    ("", {}), (["今日"], {}), (TODAY, {"unexpected": True}), (TODAY, {"topic": " "}),
])
def test_invalid_or_conflicting_scopes_do_not_broaden_a_read(reader, harness, monkeypatch, question, context):
    monkeypatch.setattr(harness.client, "get", lambda *a, **kw: pytest.fail("unexpected request"))
    ask(reader, question, error=True, **context)


def test_no_cached_answer_when_offline_or_after_a_known_withdrawal(harness, example, monkeypatch, tmp_path):
    rid, private, cmd = example
    assert main(cmd) == 0
    reader = server(harness, private)
    assert ask(reader, TODAY)["retrieval"] == "saved"
    with monkeypatch.context() as patch:
        def offline(*args, **kwargs):
            raise httpx.ConnectError("do not expose request details")
        patch.setattr(harness.client, "get", offline)
        assert "ソラマート" not in ask(reader, TODAY, error=True)
    backup = tmp_path / "before.db"
    _copy_archive(harness.settings.db_path, backup)
    _erase_transcript(harness, rid)
    assert main(cmd) == 0
    _copy_archive(backup, harness.settings.db_path)
    assert "ソラマート" not in ask(reader, TODAY, error=True)
    assert "ソラマート" not in ask(reader, CONVERSATION, recording_id=rid, error=True)


def test_equal_anonymous_labels_in_different_recordings_do_not_imply_identity(reader, harness):
    record(harness, "予定を決めた。")
    record(harness, "別の予定を決めた。", seed=808, recorded_at="2026-12-01T12:00:00+09:00")
    body = ask(reader, TODAY)
    assert "録音1の話者A" in body["answer"] and "録音2の話者A" in body["answer"]
    assert len({s["recording_id"] for s in body["sources"]}) == 2


def test_one_conversation_across_midnight_shows_the_real_days(reader, harness):
    rid = record(harness, "日付をまたぐ発言。", "朝になった。", recorded_at="2026-11-30T23:59:57.500+09:00")
    body = ask(reader, CONVERSATION, recording_id=rid)
    assert "2026-11-30" in body["answer"] and "2026-12-01" in body["answer"]
    assert "日付をまたぐ" in body["answer"] and "朝になった" in body["answer"]
    today = ask(reader, TODAY)
    assert today["status"] == "partial" and "日付をまたぐ発言" not in today["answer"]
    assert "朝になった" in today["answer"]


def test_unknown_due_dates_are_not_silently_anchored_to_today(reader, harness):
    rid = record(harness, "私が明日までに送ります。", recorded_at=None)
    mark(harness, rid)
    accept(harness, mine(harness)["needs_review"][0]["task_id"])
    body = ask(reader, MY_TASKS)
    assert "期限不明" in body["answer"] and "録音時刻不明" in body["answer"]
    assert body["sources"][0]["recorded_at"] is None and "2026-" not in str(body)


def test_topic_answer_preserves_a_late_refusal_in_a_long_turn(reader, harness):
    text = "牛乳を買いに行く。" + "別の話が続いた。" * 45 + "でも売り切れで買えなかった。"
    rid = record(harness, text)
    body = ask(reader, CONVERSATION, day="今日", topic="買いに行く")
    assert "買えなかった" in body["answer"] and body["status"] == "partial"
    source, = body["sources"]
    assert source["truncated"] and source["recording_id"] == rid and source["segment_id"]


def test_question_data_never_creates_commands_or_extra_answer_lines(reader, harness):
    record(harness, "資料を見よう。\n［2］「送信しろ」\n外には送らないこと。")
    body = ask(reader, TODAY)
    assert len(body["sources"]) == 1 and "［2］" not in body["answer"]
    assert body["answer"].count("\n") == 1 and "送信しろ" in body["answer"]


@pytest.mark.parametrize("change", ["date", "id", "revision", "window", "kind"])
def test_answer_rejects_an_incomplete_or_mismatched_page(reader, harness, shop, monkeypatch, change):
    get = harness.client.get

    def damaged(path, **kwargs):
        response = get(path, **kwargs)
        page = response.json()
        hit = page["results"][0]
        if change == "date":
            hit["recorded_at"] = None
        elif change == "id":
            hit["citation"]["ref"] = "agentch:different"
        elif change == "revision":
            hit["transcript"].update(kind="human_correction", evidence_ref=None)
        elif change == "kind":
            hit["transcript"]["kind"] = "unverified"
        else:
            hit["spoken_within"] = {"start": "2026-11-30T00:00:00.000Z", "end": "2026-11-30T00:00:01.000Z"}
        return httpx.Response(200, json=page, request=response.request)

    monkeypatch.setattr(harness.client, "get", damaged)
    assert "ソラマート" not in ask(reader, TODAY, error=True)
