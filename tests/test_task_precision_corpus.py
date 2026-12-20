"""FR-06.1 precision boundary: a small labeled synthetic Japanese/English corpus.

Every sentence is invented for this test; no names, families or real speech. The
corpus measures only these targeted surface forms, not population accuracy.
Labels: None = no candidate; otherwise (kind, commitment, speaker_owns).
"""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest
from conftest import Harness, standard_wav, texts_script

from agentch.providers import FakeTranscriptionProvider
from agentch.task_extraction import DueReference, SegmentText, extract_task_candidates, speaker_owns_sentence
from agentch.timeutil import to_ms
from test_speakers_and_tasks import SequenceDiarizer

C, R, D = "commitment", "request", "deadline"
EXPLICIT, UNCERTAIN = "explicit", "uncertain"

CORPUS: list[tuple[str, str, tuple[str, str, bool] | None]] = [
    # Clear positives (must stay explicit / keep the speaker as owner).
    ("self", "明日までに見積書を送ります。", (C, EXPLICIT, True)),
    ("self", "I'll send the deck tomorrow.", (C, EXPLICIT, True)),
    ("self", "了解しました、明日までに送ります。", (C, EXPLICIT, True)),
    ("self", "すみません、明日までに資料を準備します。", (C, EXPLICIT, True)),
    ("group", "We'll share the notes tomorrow.", (C, EXPLICIT, False)),
    ("request", "金曜日までに確認してください。", (R, UNCERTAIN, False)),
    ("request", "すみません、確認してください。", (R, UNCERTAIN, False)),
    ("request", "Can you review the draft by Friday?", (R, UNCERTAIN, False)),
    ("other", "課長が明日までに提出します。", (C, UNCERTAIN, False)),
    ("other", "She will send the report by the deadline.", (D, UNCERTAIN, False)),
    # Unambiguous refusals: not actionable.
    ("negative", "明日までには送りません。", None),
    ("negative", "申し訳ありませんが、締め切りまでに提出できません。", None),
    ("negative", "I won't make the deadline.", None),
    ("negative", "I will not send the deck by the deadline.", None),
    ("negative", "I'm afraid I won't be able to submit it by the deadline.", None),
    # Finished-only reports: not actionable; a reported change stays uncertain.
    ("completed", "締め切りまでに提出しました。", None),
    ("completed", "I've already submitted it before the deadline.", None),
    ("completed", "I sent it by the deadline.", None),
    ("completed", "We submitted the form before the deadline.", None),
    ("mixed", "I sent the draft, and I'll send the final tomorrow.", (C, UNCERTAIN, False)),
    ("change", "締め切りが来週に変更になりました。", (D, UNCERTAIN, False)),
    # Obligation is not a refusal.
    ("obligation", "明日までに提出しないといけません。", (D, UNCERTAIN, False)),
    ("obligation", "I have to send the report by the deadline.", (D, UNCERTAIN, False)),
    # Hypothetical / conditional: may stay, never explicit or self-owned.
    ("conditional", "もし時間があれば明日送ります。", (C, UNCERTAIN, False)),
    ("conditional", "If the client agrees, I'll send the contract tomorrow.", (C, UNCERTAIN, False)),
    ("conditional", "必要なら資料を共有します。", (C, UNCERTAIN, False)),
    ("hypothetical", "I would send it tomorrow if I had the file.", None),
    # Quoted / reported.
    ("quoted", "「明日までに送ります」って言ってましたよ。", (C, UNCERTAIN, False)),
    ("quoted", 'He said "I\'ll send it tomorrow."', (C, UNCERTAIN, False)),
    # Multi-sentence quotation in one segment: not split, so the quote guard covers it.
    ("quoted", "「了解です。明日までに送ります」と返事がありました。", (C, UNCERTAIN, False)),
    ("quoted", 'He said "Sure. I\'ll send it tomorrow." to me.', (C, UNCERTAIN, False)),
    # Superseded.
    ("superseded", "明日送ります、いや、やっぱり来週にします。", (C, UNCERTAIN, False)),
    ("superseded", "Actually, I'll send it next week instead.", (C, UNCERTAIN, False)),
    # Mixed contrast.
    ("mixed", "昨日の分は送りましたが、残りは明日送ります。", (C, UNCERTAIN, False)),
    ("mixed", "I'll review it, but I won't send it by Friday.", (C, UNCERTAIN, False)),
    # Proposal / deadline mention without commitment.
    ("proposal", "明日までに送りましょうか？", (D, UNCERTAIN, False)),
    ("proposal", "Shall we move the deadline to Friday?", (D, UNCERTAIN, False)),
    ("deadline", "締め切りは12月15日です。", (D, UNCERTAIN, False)),
]

_REFERENCE = DueReference(
    occurred_at_ms=to_ms(datetime(2026, 11, 30, 1, 0, tzinfo=timezone.utc)), trusted=True, tz=ZoneInfo("Asia/Tokyo")
)


def _extract(text: str):
    return extract_task_candidates([SegmentText(1, text, "A", 0, 5_000)], _REFERENCE)


@pytest.mark.parametrize(("category", "text", "expected"), CORPUS, ids=[f"{c}:{t}" for c, t, _ in CORPUS])
def test_corpus_label(category: str, text: str, expected: tuple[str, str, bool] | None) -> None:
    drafts = _extract(text)
    if expected is None:
        assert drafts == []
        return
    (draft,) = drafts
    kind, commitment, owned = expected
    assert (draft.kind, draft.commitment, draft.owner_label) == (kind, commitment, "A" if owned else None)
    assert draft.segment_id == 1 and draft.text == text
    # The admin reassignment rule agrees with extraction.
    assert speaker_owns_sentence(text) is owned


def test_no_guarded_sentence_is_explicit_or_self_owned() -> None:
    """The safety property in aggregate: only the clear self/group positives are explicit."""
    guarded = {"negative", "completed", "change", "conditional", "hypothetical", "quoted", "superseded", "mixed"}
    for category, text, _ in CORPUS:
        if category in guarded:
            for draft in _extract(text):
                assert draft.commitment == UNCERTAIN and draft.owner_label is None, text


def test_guards_keep_due_text_and_basis() -> None:
    (positive,) = _extract("明日までに見積書を送ります。")
    assert (positive.due.text, positive.due.date.isoformat(), positive.due.basis) == (
        "明日", "2026-12-01", "relative_to_recording_time",
    )
    (conditional,) = _extract("もし時間があれば明日送ります。")
    assert (conditional.due.text, conditional.due.date.isoformat(), conditional.due.basis) == (
        "明日", "2026-12-01", "relative_to_recording_time",
    )
    (deadline,) = _extract("締め切りは12月15日です。")
    assert (deadline.due.date.isoformat(), deadline.due.basis) == ("2026-12-15", "month_day_year_inferred")


def test_plain_past_does_not_drop_an_independent_promise() -> None:
    (promise,) = _extract("I sent the draft by the deadline. I'll send the final tomorrow.")
    assert (promise.text, promise.commitment, promise.owner_label) == ("I'll send the final tomorrow.", EXPLICIT, "A")
    assert (promise.segment_id, promise.due.text, promise.due.date.isoformat()) == (1, "tomorrow", "2026-12-01")


def test_a_distant_or_finished_video_does_not_hide_a_personal_promise() -> None:
    texts = [
        SegmentText(1, "動画を再生します。", "A", 0, 5_000),
        SegmentText(2, "私が明日までに送ります。", "A", 90_000, 95_000),
        SegmentText(3, "動画を再生します。これで終わりです。", "A", 95_000, 100_000),
        SegmentText(4, "私が明日までに提出します。", "A", 100_000, 105_000),
    ]
    assert [(t.segment_id, t.commitment, t.owner_label) for t in extract_task_candidates(iter(texts), _REFERENCE)] == [
        (2, EXPLICIT, "A"), (4, EXPLICIT, "A"),
    ]


def test_multi_sentence_quote_keeps_due_and_citation_and_later_promise_stays() -> None:
    quoted, own = _extract("「了解です。明日までに送ります」と。12月15日までに私が確認します。")
    assert quoted.text == "「了解です。明日までに送ります」と。"
    assert (quoted.commitment, quoted.owner_label, quoted.segment_id) == (UNCERTAIN, None, 1)
    assert (quoted.due.text, quoted.due.date.isoformat()) == ("明日", "2026-12-01")
    assert (own.commitment, own.owner_label, own.due.date.isoformat()) == (EXPLICIT, "A", "2026-12-15")


def test_read_api_follow_ups_and_admin_slot_assignment_respect_the_boundary(harness: Harness) -> None:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(
        FakeTranscriptionProvider(script=texts_script(texts)), diarizer=SequenceDiarizer(["c1", "c2", "c3"])
    )
    recording_id = harness.upload_ok(standard_wav(seed=90), recorded_at="2026-11-30T10:00:00+09:00")
    texts[recording_id] = [
        "資料は明日までに私が送ります。",
        "「明日までに送ります」って言ってましたよ。",
        "明日までには送りません。",
    ]
    harness.drain(worker)

    tasks = {t["text"]: t for t in harness.get("/v1/tasks").json()["tasks"]}
    assert set(tasks) == {texts[recording_id][0], texts[recording_id][1]}  # the refusal is not a task
    positive, quoted = tasks[texts[recording_id][0]], tasks[texts[recording_id][1]]
    assert (positive["commitment"], positive["owner"]["label"]) == ("explicit", "A")
    assert (quoted["commitment"], quoted["owner"]) == ("uncertain", None)
    assert positive["due"]["text"] == quoted["due"]["text"] == "明日"

    follow_ups = harness.get("/v1/follow-ups").json()["follow_ups"]
    assert [item["task_id"] for item in follow_ups] == [positive["task_id"]]

    quoted_segment = quoted["source"]["segment_id"]
    response = harness.client.put(
        f"/v1/admin/recordings/{recording_id}/segments/{quoted_segment}/speaker",
        headers=harness.auth("admin"),
        json={"label": "C"},
    )
    assert response.status_code == 200
    after = {t["task_id"]: t for t in harness.get("/v1/tasks").json()["tasks"]}
    assert after[quoted["task_id"]]["owner"] is None
    assert after[quoted["task_id"]]["commitment"] == "uncertain"
    assert after[positive["task_id"]]["owner"]["label"] == "A"
