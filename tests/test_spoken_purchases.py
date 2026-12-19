"""Spoken Japanese often drops the object marker. Keep the item boundary and question scope."""

import pytest
from test_daily_memory import call
from test_daily_recall import TODAY, recall
from test_japanese_answers import ask, reader
from test_purchase_follow_up import PLAN, QUESTION, YES
from test_transcript_feed import _correct_segment, _segment_ids, _transcribe

from agentch.daily_recall import recall_terms

LATER = "2026-12-01T11:10:00+09:00"
SPOKEN = "ソラマートに牛乳買いに行く。"


@pytest.mark.parametrize("plan,report", [
    (SPOKEN, "牛乳買ったよ。"),
    ("ソラマートに牛乳買いにいくね。", "別の店で牛乳買ってきた。"),
    ("ソラマートで牛乳、買ってくる。", "牛乳、買えなかった。"),
    ("ソラマートで牛乳買ってくるね。", "牛乳、もう買ったよ。"),
    ("ソラマートに牛乳買いに行ってきます。", "牛乳もう買ってきました。"),
    (PLAN, "牛乳買ってない。"),
    (PLAN, "牛乳は買ってません。"),
    (PLAN, "牛乳買えました。"),
    (PLAN, "牛乳、買えたよ。"),
    (PLAN, "牛乳買っといた。"),
    (PLAN, "牛乳は買っておいたよ。"),
    (PLAN, "牛乳はやっと買えたんだよ。"),
    (SPOKEN, "牛乳 買えませんでした。"),
])
def test_trigger_and_report_with_dropped_particle_or_spoken_verb(harness, reader, plan, report):
    _transcribe(harness, [plan], seed=9260, recorded_at=TODAY)
    after = _transcribe(harness, [report], seed=9261, recorded_at=LATER)
    live = call(reader, q=QUESTION)
    call(reader, view="brief")
    saved = call(reader, q=QUESTION)
    assert saved == {**live, "retrieval": "saved"}
    assert [item["snippet"] for item in live["results"]] == [plan, report]
    last = saved["results"][-1]
    assert last["match"] == "later_item" and last["citation"]["recording_id"] == after
    assert last["recorded_at"] == "2026-12-01T02:10:00.000Z"


@pytest.mark.parametrize("question", [
    "今日そらまーどで牛乳買った？", "今日はソラマードで、牛乳買ったっけ？",
    "今日ソラマードで牛乳、買ったかな？", "今日ソラマードで牛乳買えた？",
    "今日そらまーどで牛乳を買ったんだっけ？",
    "今日ソラマードで、牛乳もう買った？",
    "今日ソラマードで牛乳買った", "今日ソラマードで牛乳買ってきたの？",
])
def test_colloquial_topic_with_one_store_error_uses_verified_brief_and_corrections(harness, reader, question):
    _transcribe(harness, [PLAN], seed=9262, recorded_at=TODAY)
    later = _transcribe(harness, [YES], seed=9263, recorded_at=LATER)
    call(reader, view="brief")
    first = ask(reader, question)
    assert first["retrieval"] == "saved"
    assert [s["match"] for s in first["sources"]] == ["variant", "later_item"]
    assert YES in first["answer"] and first["sources"][1]["recording_id"] == later
    _correct_segment(harness, later, _segment_ids(harness, later)[0], "牛乳、買えなかったよ。")
    fixed = ask(reader, question)
    assert YES not in str(fixed) and "買えなかった" in fixed["answer"]
    assert fixed["sources"][1]["evidence_ref"].endswith("/revisions/1")


@pytest.mark.parametrize("report", [
    "低脂肪牛乳買ったよ。", "豆乳買ってきた。", "牛乳パックを買った。",
    "コーヒー牛乳を買った。", "牛乳買った？", "牛乳買ったっけ。", "牛乳買うつもりだった。",
    "牛乳買ったって聞いたよ。", "「牛乳買った」と言った。", "動画で牛乳買えた。",
    "昨日、牛乳を買った。", "先週は牛乳を買ってきたよ。", "牛乳買ってきてね。",
    "牛乳買ってから片付けた。", "牛乳を買ったのは昨日。", "牛乳買えたのかな。",
])
def test_other_item_question_or_historical_report_does_not_follow_todays_plan(harness, report):
    _transcribe(harness, [PLAN], seed=9264, recorded_at=TODAY)
    _transcribe(harness, [report], seed=9265, recorded_at=LATER)
    assert report in [r["snippet"] for r in recall(harness)["results"]]
    assert [r["snippet"] for r in recall(harness, q=QUESTION)["results"]] == [PLAN]


@pytest.mark.parametrize("plan", [
    "明日ソラマートで牛乳を買いに行く。", "昨日はソラマートへ牛乳を買いに行った。",
    "ソラマートへ牛乳買いに行く？", "動画でソラマートに牛乳買いに行く。",
])
def test_noncurrent_plan_does_not_link_a_later_report(harness, plan):
    _transcribe(harness, [plan], seed=9266, recorded_at=TODAY)
    _transcribe(harness, [YES], seed=9267, recorded_at=LATER)
    assert YES in [r["snippet"] for r in recall(harness)["results"]]
    assert YES not in str(recall(harness, q=QUESTION)["results"])


def test_literal_search_and_ordinary_topic_terms_do_not_change(harness):
    _transcribe(harness, [PLAN], seed=9268, recorded_at=TODAY)
    assert not harness.search("そらまーどで牛乳買った？")["results"]
    assert recall_terms("ソラマードで牛乳買った") == ["ソラマードで牛乳買った"]
    assert recall_terms("買った？") == ["買った?"]
    assert recall_terms("「ソラマードで牛乳買った？」") == ["「ソラマードで牛乳買った?」"]


@pytest.mark.parametrize("plan,other", [
    ("ソラマートに牛乳をやめて卵を買いに行く。", "卵を買った。"),
    ("ソラマートで牛乳パックを買う。", "牛乳パック買ったよ。"),
    ("ソラマートでコーヒー牛乳を買う。", "コーヒー牛乳買った。"),
])
def test_another_planned_item_cannot_seed_a_link_for_a_question_about_milk(harness, reader, plan, other):
    _transcribe(harness, [plan], seed=9269, recorded_at=TODAY)
    _transcribe(harness, [other], seed=9270, recorded_at=LATER)
    call(reader, view="brief")
    answer = ask(reader, "今日ソラマードで牛乳買った？")
    assert plan in answer["answer"]  # A direct textual lead, never a link to the other purchase.
    assert other not in answer["answer"] and "later_item" not in str(answer)


@pytest.mark.parametrize("question", ["今日ソラマードでお茶買った？", "今日そらまーどで買った？"])
def test_shop_only_or_honorific_item_question_keeps_the_named_follow_up(harness, reader, question):
    _transcribe(harness, ["ソラマートにお茶を買いに行く。"], seed=9271, recorded_at=TODAY)
    _transcribe(harness, ["別の店でお茶買ったよ。"], seed=9272, recorded_at=LATER)
    answer = ask(reader, question)
    assert [s["match"] for s in answer["sources"]] == ["variant", "later_item"]


def test_question_without_item_does_not_turn_the_question_mark_into_a_required_term(harness, reader):
    _transcribe(harness, [YES], seed=9273, recorded_at=TODAY)
    assert YES in ask(reader, "今日、買った？")["answer"]
