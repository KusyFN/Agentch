"""Immutable speaker labels, later renames and resets, and task candidates with review state."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest
from conftest import Harness, standard_wav, texts_script

from agentch.audio import PcmAudio
from agentch.diarization import DiarizationError, SegmentSpan, assign_stable_labels
from agentch.providers import FakeTranscriptionProvider
from agentch.task_extraction import DueReference, SegmentText, extract_task_candidates
from agentch.timeutil import to_ms


class SequenceDiarizer:
    """Test diarizer that returns fixed anonymous cluster keys in segment order."""

    name = "test-sequence"

    def __init__(self, keys: Sequence[str | None]) -> None:
        self.keys = keys

    def assign(self, pcm: PcmAudio, segments: Sequence[SegmentSpan]) -> list[str | None]:
        return [self.keys[i % len(self.keys)] for i in range(len(segments))]


@pytest.fixture
def labeled_recording(harness: Harness) -> str:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(
        FakeTranscriptionProvider(script=texts_script(texts)),
        diarizer=SequenceDiarizer(["cluster-9", "cluster-3"]),
    )
    recording_id = harness.upload_ok(standard_wav(seed=50), recorded_at="2026-11-30T10:00:00+09:00")
    texts[recording_id] = ["資料は明日までに私が送ります。", "よろしくお願いします"]
    harness.drain(worker)
    return recording_id


def _core(speaker: dict | None) -> dict | None:
    """The pre-FR-04.2 speaker fields; speaker_id and relation_to_owner are tested separately."""
    if speaker is None:
        return None
    return {key: speaker[key] for key in ("label", "display_name", "status")}


def _speakers(harness: Harness, recording_id: str) -> list[dict]:
    segments = harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]
    return [_core(segment["speaker"]) for segment in segments]


def _rename(harness: Harness, recording_id: str, label: str, name: str, scope: str = "admin"):
    return harness.client.put(
        f"/v1/admin/recordings/{recording_id}/speakers/{label}", headers=harness.auth(scope), json={"display_name": name}
    )


def test_diarized_segments_get_labels_in_order_of_first_appearance_and_no_names(
    harness: Harness, labeled_recording: str
) -> None:
    assert _speakers(harness, labeled_recording) == [
        {"label": "A", "display_name": None, "status": "labeled"},
        {"label": "B", "display_name": None, "status": "labeled"},
    ]
    recording = harness.get(f"/v1/recordings/{labeled_recording}").json()
    assert recording["diarization_status"] == "completed"
    assert [s["label"] for s in recording["speakers"]] == ["A", "B"]


def test_later_rename_is_reflected_everywhere_and_reset_keeps_the_label(
    harness: Harness, labeled_recording: str
) -> None:
    assert _rename(harness, labeled_recording, "A", "佐藤", scope="read").status_code == 403

    assert _rename(harness, labeled_recording, "A", "佐藤").status_code == 200
    (hit,) = harness.search("資料", speaker_name="佐藤")["results"]
    assert _core(hit["speaker"]) == {"label": "A", "display_name": "佐藤", "status": "labeled"}
    (task,) = harness.get("/v1/tasks").json()["tasks"]
    assert _core(task["owner"]) == {"label": "A", "display_name": "佐藤", "status": "labeled"}

    assert _rename(harness, labeled_recording, "A", "佐藤 花子").status_code == 200
    assert harness.search("資料", speaker_name="佐藤")["results"] == []
    assert len(harness.search("資料", speaker_name="佐藤 花子")["results"]) == 1
    assert harness.search("資料", speaker_label="A")["results"][0]["speaker"]["display_name"] == "佐藤 花子"

    reset = harness.client.delete(
        f"/v1/admin/recordings/{labeled_recording}/speakers/A/name", headers=harness.auth("admin")
    )
    assert reset.status_code == 200
    assert _speakers(harness, labeled_recording)[0] == {"label": "A", "display_name": None, "status": "labeled"}


def test_rename_rejects_unknown_labels_and_blank_names(harness: Harness, labeled_recording: str) -> None:
    assert _rename(harness, labeled_recording, "C", "鈴木").status_code == 404
    assert _rename(harness, labeled_recording, "a", "鈴木").status_code == 422
    assert _rename(harness, labeled_recording, "B", "​").status_code == 422


def test_without_diarizer_speakers_are_unknown_not_guessed(harness: Harness) -> None:
    recording_id = harness.upload_ok(standard_wav(seed=51))
    harness.drain(harness.make_worker())

    recording = harness.get(f"/v1/recordings/{recording_id}").json()
    assert recording["diarization_status"] == "not_attempted"
    assert recording["speakers"] == []
    assert all(s == {"label": None, "display_name": None, "status": "unknown"} for s in _speakers(harness, recording_id))
    assert len(harness.search("合成", speaker_label="unknown")["results"]) == 2


def _assign(harness: Harness, recording_id: str, segment_id: int, label: str | None, scope: str = "admin"):
    return harness.client.put(
        f"/v1/admin/recordings/{recording_id}/segments/{segment_id}/speaker",
        headers=harness.auth(scope),
        json={"label": label},
    )


def test_manual_speaker_assignment_without_diarizer_then_rename_and_clear(harness: Harness) -> None:
    texts: dict[str, list[str]] = {}
    worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(texts)))
    recording_id = harness.upload_ok(standard_wav(seed=53), recorded_at="2026-11-30T10:00:00+09:00")
    other_id = harness.upload_ok(standard_wav(seed=54), recorded_at="2026-11-30T11:00:00+09:00")
    texts[recording_id] = ["資料は明日までに私が送ります。", "よろしくお願いします"]
    texts[other_id] = ["資料は明日までに私が送ります。", "よろしくお願いします"]
    harness.drain(worker)
    before = harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]
    first_id = before[0]["citation"]["segment_id"]

    for scope in ("read", "ingest"):
        assert _assign(harness, recording_id, first_id, "A", scope=scope).status_code == 403
    assert _assign(harness, other_id, first_id, "A").status_code == 404
    assert _assign(harness, recording_id, first_id, "a").status_code == 422

    response = _assign(harness, recording_id, first_id, "A")
    assert response.status_code == 200
    body = response.json()
    assert (body["recording_id"], body["segment_id"]) == (recording_id, first_id)
    assert _core(body["speaker"]) == {"label": "A", "display_name": None, "status": "labeled"}
    assert body["speaker"]["relation_to_owner"] == "unknown"
    after = harness.get(f"/v1/recordings/{recording_id}/segments").json()["segments"]
    assert [(s["citation"], s["text"]) for s in after] == [(s["citation"], s["text"]) for s in before]
    assert after[1]["speaker"]["status"] == "unknown"

    assert _rename(harness, recording_id, "A", "佐藤").status_code == 200
    (hit,) = harness.search("資料", speaker_name="佐藤")["results"]
    assert hit["citation"]["recording_id"] == recording_id
    assert _core(hit["speaker"]) == {"label": "A", "display_name": "佐藤", "status": "labeled"}
    tasks = {t["source"]["recording_id"]: t for t in harness.get("/v1/tasks").json()["tasks"]}
    assert _core(tasks[recording_id]["owner"]) == {"label": "A", "display_name": "佐藤", "status": "labeled"}
    assert tasks[other_id]["owner"] is None
    other_speakers = harness.get(f"/v1/recordings/{other_id}").json()["speakers"]
    assert other_speakers == []

    assert _assign(harness, recording_id, first_id, None).status_code == 200
    assert harness.search("資料", speaker_name="佐藤")["results"] == []
    assert len(harness.search("資料", speaker_label="unknown")["results"]) == 2
    (task, _) = sorted(harness.get("/v1/tasks").json()["tasks"], key=lambda t: t["source"]["recording_id"] != recording_id)
    assert task["owner"] is None


def test_manual_assignment_keeps_non_derived_task_owner_null(harness: Harness, labeled_recording: str) -> None:
    segments = harness.get(f"/v1/recordings/{labeled_recording}/segments").json()["segments"]
    second_id = segments[1]["citation"]["segment_id"]

    assert _assign(harness, labeled_recording, second_id, "C").status_code == 200

    assert _speakers(harness, labeled_recording)[1]["label"] == "C"
    assert [s["label"] for s in harness.get(f"/v1/recordings/{labeled_recording}").json()["speakers"]] == ["A", "B", "C"]
    (task,) = harness.get("/v1/tasks").json()["tasks"]
    assert task["owner"]["label"] == "A"


def test_failing_diarizer_leaves_speakers_unknown_and_transcript_intact(harness: Harness) -> None:
    class BrokenDiarizer:
        name = "broken"

        def assign(self, pcm, segments):
            raise RuntimeError("model unavailable")

    recording_id = harness.upload_ok(standard_wav(seed=52))
    harness.drain(harness.make_worker(diarizer=BrokenDiarizer()))

    recording = harness.get(f"/v1/recordings/{recording_id}").json()
    assert recording["status"] == "transcribed"
    assert recording["diarization_status"] == "failed"
    assert recording["speakers"] == []


def test_stable_labels_reject_more_than_26_clusters() -> None:
    assert assign_stable_labels(["x", None, "y", "x"]) == (["A", None, "B", "A"], ["A", "B"])
    with pytest.raises(DiarizationError):
        assign_stable_labels([str(i) for i in range(27)])


def test_task_candidates_distinguish_explicit_and_uncertain_commitments() -> None:
    reference = DueReference(
        occurred_at_ms=to_ms(datetime(2026, 11, 30, 1, 0, tzinfo=timezone.utc)), trusted=True, tz=ZoneInfo("Asia/Tokyo")
    )
    drafts = extract_task_candidates(
        [
            SegmentText(1, "明日までに見積書を送ります。", "A", 0, 5_000),
            SegmentText(2, "たぶん来週資料を共有します。", "B", 0, 5_000),
            SegmentText(3, "確認してください。", "A", 0, 5_000),
            SegmentText(4, "今日はいい天気ですね。よろしくお願いします。", "B", 0, 5_000),
            SegmentText(5, "12月15日までに田中さんが提出します。", None, 0, 5_000),
            SegmentText(6, "I'll send the deck on 2026-12-03.", "B", 0, 5_000),
            SegmentText(7, "送りますか？", "A", 0, 5_000),
        ],
        reference,
    )
    by_segment = {draft.segment_id: draft for draft in drafts}

    assert set(by_segment) == {1, 2, 3, 5, 6, 7}
    explicit = by_segment[1]
    assert (explicit.kind, explicit.commitment, explicit.owner_label) == ("commitment", "explicit", "A")
    assert (explicit.due.text, explicit.due.date.isoformat(), explicit.due.basis) == (
        "明日", "2026-12-01", "relative_to_recording_time",
    )
    hedged = by_segment[2]
    assert (hedged.commitment, hedged.owner_label, hedged.due.text, hedged.due.date) == ("uncertain", "B", "来週", None)
    request = by_segment[3]
    assert (request.kind, request.commitment, request.owner_label) == ("request", "uncertain", None)
    third_party = by_segment[5]
    assert (third_party.commitment, third_party.owner_label) == ("uncertain", None)
    assert (third_party.due.date.isoformat(), third_party.due.basis) == ("2026-12-15", "month_day_year_inferred")
    english = by_segment[6]
    assert (english.commitment, english.owner_label, english.due.basis) == ("explicit", "B", "explicit_date")
    question = by_segment[7]
    assert (question.commitment, question.owner_label) == ("uncertain", None)


def test_relative_due_dates_need_a_trusted_recording_time() -> None:
    reference = DueReference(occurred_at_ms=0, trusted=False, tz=ZoneInfo("UTC"))

    (draft,) = extract_task_candidates([SegmentText(1, "明日までに送ります。", "A", 0, 5_000)], reference)

    assert (draft.due.text, draft.due.date, draft.due.basis) == ("明日", None, None)
    assert draft.due.reference == "unknown_recording_time"


def test_relative_due_date_uses_the_chunk_local_date_and_refuses_a_chunk_spanning_midnight() -> None:
    # Recording starts 23:50 JST on 2026-11-30.
    reference = DueReference(
        occurred_at_ms=to_ms(datetime(2026, 11, 30, 14, 50, tzinfo=timezone.utc)), trusted=True, tz=ZoneInfo("Asia/Tokyo")
    )
    minute = 60_000
    drafts = extract_task_candidates(
        [
            SegmentText(1, "明日までに送ります。", "A", 0, 5 * minute),  # 23:50-23:55, same day
            SegmentText(2, "明日までに送ります。", "A", 8 * minute, 12 * minute),  # 23:58-00:02, spans midnight
            SegmentText(3, "明日までに送ります。", "A", 15 * minute, 20 * minute),  # 00:05-00:10, next day
            SegmentText(4, "2026-12-24までに送ります。", "A", 8 * minute, 12 * minute),  # explicit date unaffected
        ],
        reference,
    )
    by_segment = {draft.segment_id: draft.due for draft in drafts}

    assert (by_segment[1].date.isoformat(), by_segment[1].reference) == ("2026-12-01", "chunk_local_date")
    assert (by_segment[2].date, by_segment[2].basis, by_segment[2].reference) == (
        None, None, "chunk_spans_local_midnight",
    )
    assert (by_segment[3].date.isoformat(), by_segment[3].reference) == ("2026-12-02", "chunk_local_date")
    assert (by_segment[4].date.isoformat(), by_segment[4].basis, by_segment[4].reference) == (
        "2026-12-24", "explicit_date", None,
    )


def test_chunk_ending_exactly_at_local_midnight_stays_on_its_day() -> None:
    reference = DueReference(
        occurred_at_ms=to_ms(datetime(2026, 11, 30, 14, 55, tzinfo=timezone.utc)), trusted=True, tz=ZoneInfo("Asia/Tokyo")
    )
    (draft,) = extract_task_candidates([SegmentText(1, "明日までに送ります。", "A", 0, 5 * 60_000)], reference)

    assert (draft.due.date.isoformat(), draft.due.reference) == ("2026-12-01", "chunk_local_date")


def test_task_review_is_local_admin_state_and_read_only_for_agents(harness: Harness, labeled_recording: str) -> None:
    (task,) = harness.get("/v1/tasks").json()["tasks"]
    assert task["source"]["recording_id"] == labeled_recording
    assert task["commitment"] == "explicit"
    assert task["review"]["state"] == "pending"
    path = f"/v1/admin/tasks/{task['task_id']}"

    assert harness.client.patch(path, headers=harness.auth("read"), json={"review_state": "accepted"}).status_code == 403
    response = harness.client.patch(
        path, headers=harness.auth("admin"), json={"review_state": "accepted", "note": "今週中に対応"}
    )

    assert response.status_code == 200
    assert response.json()["review"]["state"] == "accepted"
    assert harness.get("/v1/tasks", review_state="accepted").json()["tasks"][0]["review"]["note"] == "今週中に対応"
    assert harness.get("/v1/tasks", review_state="pending").json()["tasks"] == []
