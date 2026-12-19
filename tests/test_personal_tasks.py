"""Only current, explicitly self-owned promises can answer 自分がやることは？"""

import json

import pytest
from conftest import Harness, standard_wav, texts_script
from test_speakers_and_tasks import SequenceDiarizer
from test_transcript_feed import _admin, _correct_segment, _erase_transcript

from agentch.db import connect
from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider

PATH = "/v1/tasks/mine"
START = "2026-12-01T09:00:00+09:00"


def record(harness: Harness, first: str, second: str = "", *, seed=800, recorded_at=START) -> str:
    rid = harness.upload_ok(standard_wav(seed), recorded_at=recorded_at)
    worker = harness.make_worker(
        FakeTranscriptionProvider(script=texts_script({rid: [first, second]})),
        diarizer=SequenceDiarizer(["speaker-a", "speaker-b"]),
    )
    harness.drain(worker)
    return rid


def mark(harness: Harness, rid: str, label="A"):
    _admin(harness, "PUT", f"/v1/admin/recordings/{rid}/self-speaker", json={"label": label})


def accept(harness: Harness, task_id: int):
    _admin(harness, "PATCH", f"/v1/admin/tasks/{task_id}", json={"review_state": "accepted", "note": "非公開メモ"})


def mine(harness: Harness, **params):
    response = harness.get(PATH, **params)
    assert response.status_code == 200
    assert "no-store" in response.headers["cache-control"]
    assert "非公開メモ" not in response.text
    return response.json()


@pytest.mark.parametrize("text", [
    "動画では私が明日までに送ります。",
    "テレビの音声です。明日までに提出します。",
    "配信者が明日までに資料を共有します。",
    "先方が明日までに連絡します。",
    "母が明日までに予約します。",
    "彼女は明日までに確認します。",
    "明日までに送りますか。",
    "動画の中で明日までに提出します。",
    "山田が明日までに送ります。",
    "司会者：私が明日までに提出します。",
    "明日までに送りますと話していた。",
    "明日までに提出しますとのことです。",
    "明日の午前中に田中が資料を送ります。",
    "さっきの件はアキラが明日までに提出します。",
    "鈴木さんによると明日までに資料を共有します。",
    "明日までに提出しますって。",
    "明日までに連絡しますと先方から返事が来た。",
    "動画内で明日までに送ります。",
    "さっきの配信の切り抜きです。私が明日までに送ります。",
    "ここからは動画の音です。私が明日までに送ります。",
    "明日までに送ります。と、田中さんが話していました。",
    "田中さん：私が明日までに連絡します。",
    "僕たちが明日までに対応します。",
    "私たちで明日までに資料を送ります。",
    "私が明日までに共有します。これは動画のセリフです。",
    "動画の音声を聞いてみて。私が明日までに提出します。",
])
def test_reported_or_questioned_promises_cannot_be_assigned_to_the_owner(harness: Harness, text: str) -> None:
    rid = record(harness, text)
    mark(harness, rid)
    task, = harness.get("/v1/tasks").json()["tasks"]
    assert task["commitment"] == "uncertain" and task["owner"] is None
    sid = task["source"]["segment_id"]
    _admin(harness, "PUT", f"/v1/admin/recordings/{rid}/segments/{sid}/speaker", json={"label": "A"})
    assert harness.get("/v1/tasks").json()["tasks"][0]["owner"] is None
    accept(harness, task["task_id"])
    assert mine(harness)["confirmed"] == [] and not mine(harness)["needs_review"]


def test_personal_tasks_split_review_state_keep_citations_and_exclude_other_speakers(harness: Harness) -> None:
    rid = record(harness, "動画を明日までに送ります。資料を確認します。", "私が報告書を作成します。")
    candidates = {t["text"]: t["task_id"] for t in harness.get("/v1/tasks").json()["tasks"]}
    accepted = candidates["動画を明日までに送ります。"]
    accept(harness, accepted)
    accept(harness, candidates["私が報告書を作成します。"])
    assert not mine(harness)["confirmed"] and not mine(harness)["needs_review"]
    mark(harness, rid)
    body = mine(harness)
    promise, = body["confirmed"]
    unreviewed, = body["needs_review"]
    assert promise["task_id"] == accepted
    assert promise["owner_relation"] == promise["source_speaker"]["relation_to_owner"] == "self"
    assert promise["due"]["date"] == "2026-12-02"
    assert unreviewed["review"]["state"] == "pending" and unreviewed["due"]["date"] is None
    assert promise["source"]["recorded_at"] == "2026-12-01T00:00:00.000Z"
    assert promise["source"]["spoken_within"]["start"] and promise["source"]["ref"].startswith(f"agentch:{rid}/")
    assert mine(harness, task_id=accepted)["confirmed"] == [promise]
    page = mine(harness, limit=1)
    assert page["confirmed"] == [promise] and not page["needs_review"]
    assert mine(harness, limit=1, after_id=page["next_after_id"])["needs_review"] == [unreviewed]
    mark(harness, rid, "B")
    assert [t["text"] for t in mine(harness)["confirmed"]] == ["私が報告書を作成します。"]
    assert not mine(harness)["needs_review"]


@pytest.mark.parametrize(("first", "second", "speaker"), [
    ("これから動画を再生します。", "私が明日までに提出します。", "B"),
    ("テレビの音声です。", "明日までに連絡します。", "B"),
    ("友人のメッセージを読みます。", "明日までに資料を送ります。", "B"),
    ("先方の返事は「了解です。", "私が明日までに用意しておきます。", "B"),
    ("私が明日までに資料を送ります。", "と田中さんが言っていました。", "A"),
    ("明日までに提出します。", "とのことです。", "A"),
    ("明日までに提出します。", "これが動画のセリフです。", "A"),
])
def test_adjacent_attribution_survives_reassignment_and_review(harness, first, second, speaker):
    rid = record(harness, first, second)
    mark(harness, rid, speaker)
    task, = harness.get("/v1/tasks").json()["tasks"]
    assert (task["commitment"], task["owner"]) == ("uncertain", None)
    sid = task["source"]["segment_id"]
    _admin(harness, "PUT", f"/v1/admin/recordings/{rid}/segments/{sid}/speaker", json={"label": speaker})
    assert harness.get("/v1/tasks").json()["tasks"][0]["owner"] is None
    accept(harness, task["task_id"])
    assert not mine(harness)["confirmed"]


@pytest.mark.parametrize("text", [
    "田中さんに明日までに動画を送ります。",
    "私が来週の会議の資料を明日までに提出します。",
    "動画の編集は私が明日までにやります。",
    "明日、自分が連絡します。",
    "資料は当方が明日までに送ります。",
    "動画の音量を明日までに確認します。",
    "動画の音声を明日までに送ります。",
    "明日までに動画の切り抜きを送ります。",
    "明日までにちゃんと連絡します。",
    "明日、鈴木さんと話してから連絡します。",
])
def test_a_recipient_or_video_as_object_does_not_override_a_personal_promise(harness, text):
    rid = record(harness, "予定を確認しましょう。", text)
    mark(harness, rid, "B")
    task, = mine(harness)["needs_review"]
    assert task["text"] == text


def test_read_time_recheck_includes_preexisting_tasks_and_precedes_paging(harness: Harness) -> None:
    rid = record(harness, "テレビでは明日までに送ります。", seed=813)
    mark(harness, rid)
    # Simulate a task classified by an older extractor. Do not rewrite historical rows on upgrade.
    conn = connect(harness.settings.db_path)
    try:
        conn.execute("UPDATE task_candidates SET commitment='explicit', owner_label='A', review_state='accepted'")
    finally:
        conn.close()
    other = record(harness, "私が明日までに提出します。", seed=814)
    mark(harness, other)
    page = mine(harness, limit=1)
    assert not page["confirmed"] and page["next_after_id"] is None
    assert page["needs_review"][0]["source"]["recording_id"] == other


def test_historical_flag_cannot_override_hedging_or_other_attribution(harness):
    rid = record(harness, "たぶん明日までに送ります。", "明日までに資料を提出します。")
    mark(harness, rid, "A")
    conn = connect(harness.settings.db_path)
    try:
        conn.execute("UPDATE task_candidates SET commitment='explicit', review_state='accepted'")
    finally:
        conn.close()
    assert not mine(harness)["confirmed"]
    mark(harness, rid, "B")
    assert len(mine(harness)["confirmed"]) == 1


def test_unknown_date_does_not_turn_into_receipt_and_holds_apply_at_each_read(harness: Harness) -> None:
    rid = record(harness, "私が明日までに送ります。", recorded_at=None)
    mark(harness, rid)
    task, = mine(harness)["needs_review"]
    task_id = task["task_id"]
    assert task["source"]["recorded_at"] is None and task["source"]["spoken_at"] is None
    assert task["due"]["date"] is None
    accept(harness, task_id)
    url = f"/v1/admin/tasks/{task_id}"
    _admin(harness, "PUT", url + "/completion", json={})
    assert not mine(harness)["confirmed"]
    _admin(harness, "DELETE", url + "/completion")
    _admin(harness, "POST", url + "/cancel", json={"expected_revision": 0, "reason": "合成"})
    assert not mine(harness)["confirmed"]
    _admin(harness, "POST", url + "/restore", json={"expected_revision": 1})
    assert len(mine(harness)["confirmed"]) == 1
    _correct_segment(harness, rid, task["source"]["segment_id"], "送らない。")
    assert not mine(harness)["confirmed"]
    _erase_transcript(harness, rid)
    assert not mine(harness)["confirmed"]


def test_mcp_and_read_scope_only(harness: Harness) -> None:
    rid = record(harness, "私が明日までに送ります。")
    mark(harness, rid)
    for scope in ("admin", "ingest"):
        assert harness.get(PATH, scope=scope).status_code == 403
    for params in [{"task_id": 1, "after_id": 1}, {"after_id": 2**64}, {"after_id": -1}, {"limit": 101}]:
        assert harness.get(PATH, **params).status_code == 422
    response = McpServer(harness.client, harness.tokens["read"]).handle_message(
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "list_my_tasks"}})
    assert json.loads(response["result"]["content"][0]["text"]) == mine(harness)
