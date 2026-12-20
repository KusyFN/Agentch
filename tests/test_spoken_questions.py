"""Common one-line Japanese questions must keep their day and topic scope."""

import json

import pytest
from test_ask_cli import _ask
from test_daily_recall import TODAY, YESTERDAY
from test_japanese_answers import CONVERSATION, MY_TASKS, ask, reader
from test_personal_tasks import accept, mark, mine, record
from test_saved_briefs import example
from test_transcript_feed import _correct_segment, _erase_transcript, _segment_ids, feed

from agentch.cli import main


@pytest.fixture
def discussion(harness):
    rid = record(harness, "予算は二案あります。", "二案目で決めます。", recorded_at=YESTERDAY, seed=9721)
    mark(harness, rid)
    record(harness, "予算は今日は未定です。", recorded_at=TODAY, seed=9722)
    record(harness, "予算の日時が不明です。", recorded_at=None, seed=9723)
    record(harness, "議事録の別件です。", recorded_at=YESTERDAY, seed=9724)
    return rid


@pytest.mark.parametrize("question", [
    "昨日の予算の話で誰が何を言った？",
    "昨日、予算について誰が何を話した？",
    "昨日は予算の件で、誰が何て言ってたっけ？",
    "昨日の予算の打ち合わせで誰が何と言っていましたか？",
    "昨日の「予算」の会議で誰が何を話しましたか。",
    "2026-11-30の予算について、誰が何を言ったの？",
])
def test_spoken_topic_and_day_match_the_same_explicit_question_with_one_read(
    harness, discussion, reader, monkeypatch, question,
):
    direct = ask(reader, CONVERSATION, day="昨日", topic="予算")
    calls = []
    get = harness.client.get

    def observed(path, **kwargs):
        calls.append((path, kwargs["params"]))
        return get(path, **kwargs)

    monkeypatch.setattr(harness.client, "get", observed)
    answer = ask(reader, question)
    assert answer["day"] == "2026-11-30" and answer["sources"] == direct["sources"]
    assert {s["recording_id"] for s in answer["sources"]} == {discussion}
    assert "二案目" in answer["answer"] and "録音者本人" in answer["answer"]
    assert all(x not in str(answer) for x in ("未定", "日時が不明", "別件"))
    assert len(calls) == 1 and calls[0][0] == "/v1/recall" and calls[0][1]["q"] == "予算"


@pytest.mark.parametrize("question", [
    "昨日は何があった？", "昨日、何してたっけ？", "昨日のまとめを教えて。", "昨日はどんな一日だった？",
])
def test_day_variants_use_a_saved_brief_instead_of_searching_the_words(reader, discussion, question):
    expected = ask(reader, "昨日何をした？")
    actual = ask(reader, question)
    assert actual["retrieval"] == "saved" and actual["sources"] == expected["sources"]
    assert "未定" not in str(actual) and "日時が不明" not in str(actual)


@pytest.mark.parametrize("question", [
    "自分のやることは？", "私がやることを教えて", "やることは何だっけ？", "自分のToDoは？",
])
def test_task_variants_still_require_the_designated_owner(reader, harness, question):
    rid = record(harness, "私が今日までに資料を提出します。", seed=9728)
    assert ask(reader, question)["status"] == "no_evidence"
    mark(harness, rid)
    accept(harness, mine(harness)["needs_review"][0]["task_id"])
    assert ask(reader, question) == ask(reader, MY_TASKS)


@pytest.mark.parametrize("question", [
    "昨日のあの会話で誰が何を言った？", "昨日の会議で誰が何を言った？",
    "予算の話で誰が何を言った？", "その会話で誰が何て言ってた？",
    "昨日と今日の予算の話で誰が何を言った？",
    "昨日のあの件について、誰が何を話した？",
])
def test_never_guess_a_conversation_or_silently_drop_a_day(harness, reader, monkeypatch, question):
    monkeypatch.setattr(harness.client, "get", lambda *a, **k: pytest.fail("no unscoped read"))
    assert ask(reader, question)["status"] == "needs_context"


def test_inline_scope_cannot_override_an_explicit_filter(harness, reader, discussion, monkeypatch):
    question = "昨日の予算の話で誰が何を言った？"
    valid = ask(reader, question, recording_id=discussion, topic="予算", day="昨日")
    assert {s["recording_id"] for s in valid["sources"]} == {discussion}
    monkeypatch.setattr(harness.client, "get", lambda *a, **k: pytest.fail("conflicting scope"))
    for context in ({"topic": "別件"}, {"day": "今日"}):
        ask(reader, question, error=True, **context)


@pytest.mark.parametrize("word", ["のり", "はさみ"])
def test_a_comma_ends_the_date_without_removing_the_first_kana_of_the_topic(harness, reader, word):
    rid = record(harness, f"{word}を用意します。", seed=9725)
    record(harness, "りんごとさみだれ。", seed=9726)
    answer = ask(reader, f"今日、{word}の件で誰が何を言った？")
    assert [s["recording_id"] for s in answer["sources"]] == [rid]


def test_inline_question_validates_saved_quotes_and_honors_corrections_in_the_cli(
    harness, example, monkeypatch, capsys,
):
    rid, private, cmd = example
    assert main(cmd) == 0
    capsys.readouterr()
    query = "今日の牛乳の話で誰が何を言った？"

    def answer():
        return json.loads(_ask(monkeypatch, capsys, query, "--summary-dir", str(private / "summaries"), "--json"))

    first = answer()
    assert first["retrieval"] == "saved" and "買った" in first["answer"]
    _correct_segment(harness, rid, _segment_ids(harness, rid)[0], "牛乳を買えなかった。")
    assert "買えなかった" in answer()["answer"]
    _erase_transcript(harness, rid)
    assert answer()["status"] == "no_evidence"
