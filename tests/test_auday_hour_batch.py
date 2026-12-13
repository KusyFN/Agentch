"""Production-shaped Auday hour batch: 18 sequenced parts of one recording hour, end to end through the native
Auday async intake, a worker handover, transport resends, async result retrieval and read-only ``/v1/search``.

Scope, stated so nobody over-reads this test:

* Each part is a short (1.8 s) synthetic 16 kHz PCM WAV with unique bytes. The parts carry source timestamps
  that span almost 60 minutes of one recording hour (2026-12-01 10:00:00 to 10:59:30 +09:00). This is NOT 60 minutes
  of audio, says nothing about model runtime or cost, does not use the real Auday client and measures nothing
  on a VPS. The 1-hour single-file bound of async mode is covered by ``test_auday_async.py``.
* The recording time travels in the documented, already supported ``recorded_at`` form field (ISO 8601 with a
  UTC offset, see docs/api.md). Whether the real Auday app sends that field is unverified
  (docs/validation-gaps.md); the filename imitates a per-part Auday name but Agentch never derives time from a
  filename, so it is transport realism only. The fixture provisions fresh test tokens; all recording and
  job activity is exercised through HTTP (ingest, async status/result, read, and the admin job list).
* Agentch has no notion of a "part N of M" batch. The sequence is the source timeline: proving "no missing or
  repeated part" means proving exactly one recording, one task, one job, one result and (for speech parts)
  one segment per original upload, in source-time order, across a worker handover and duplicate resends.
* Fake provider and generated audio only: no network, secrets, live audio or user data. The result-token key
  is generated per test. Status is never long-polled, so the test does not sleep.
"""

from __future__ import annotations

import dataclasses
import secrets
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agentch.api import create_app
from agentch.auday_async import KEY_FILE_ENV
from agentch.auth import SCOPES, create_token
from agentch.config import Settings
from agentch.db import connect
from agentch.providers import ChunkContext, FakeTranscriptionProvider, TranscriptionResult, TranscriptSegment
from agentch.timeutil import to_ms

from conftest import LOUD, SILENCE, FrozenClock, Harness, synth_samples, wav_bytes

INTAKE = "/v1/audio/transcriptions"
JOBS = "/v1/audio/transcriptions/jobs"
ASYNC_HEADER = {"X-Auday-Async": "1"}

JST = timezone(timedelta(hours=9))
RECORDING_DATE = "2026-12-01"  # in AGENTCH_TIMEZONE (Asia/Tokyo, the settings fixture)
PREVIOUS_DATE = "2026-11-30"
HOUR_START = datetime(2026, 12, 1, 10, 0, 0, tzinfo=JST)
PART_COUNT = 18
PART_SPACING = timedelta(seconds=210)  # part 18 starts at 10:59:30, so the source timeline spans the hour
SILENT_PARTS = frozenset({5, 10, 15})  # 1-based; Auday-style pauses that must yield an honest empty result
SEARCH_TERM = "hourmark"
# 1.8 s per part. Speech is padded by the VAD (400 ms each side), so one speech part is exactly one chunk.
SPEECH_LAYOUT = [(500, SILENCE), (800, LOUD), (500, SILENCE)]
SILENT_LAYOUT = [(1800, SILENCE)]
PART_SECONDS = 1.8
FIRST_WORKER_JOBS = 7  # bounded subset handled before the handover
# One neighbouring-date decoy: 30 s before midnight on the previous Tokyo date, same search term.
DECOY_RECORDED_AT = datetime(2026, 11, 30, 23, 59, 30, tzinfo=JST)
DECOY_TEXT = f"{SEARCH_TERM} decoy previous day 23:59:30"


@dataclass(frozen=True)
class Part:
    number: int  # 1-based position in the hour
    recorded_at: datetime
    speech: bool
    audio: bytes

    @property
    def text(self) -> str:
        return f"{SEARCH_TERM} part {self.number:02d} {self.recorded_at:%H:%M:%S}"

    @property
    def filename(self) -> str:
        return f"auday-{self.recorded_at:%Y%m%d-%H%M%S}-part{self.number:02d}.wav"

    @property
    def utc_iso(self) -> str:
        return self.recorded_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _hour_parts() -> list[Part]:
    parts = []
    for number in range(1, PART_COUNT + 1):
        speech = number not in SILENT_PARTS
        # A distinct noise seed per part gives distinct bytes, so no two parts deduplicate into one recording.
        audio = wav_bytes(synth_samples(SPEECH_LAYOUT if speech else SILENT_LAYOUT, seed=7000 + number))
        parts.append(Part(number, HOUR_START + PART_SPACING * (number - 1), speech, audio))
    return parts


class TextByRecording:
    """Deterministic fake transcript: the planted text of the part whose recording is being transcribed.

    Recording ids are random, so the map is filled from the read API after upload and before any worker
    exists. An unmapped recording or a second chunk fails loudly instead of returning plausible text.
    """

    def __init__(self) -> None:
        self.texts: dict[str, str] = {}

    def __call__(self, context: ChunkContext) -> TranscriptionResult:
        assert context.chunk_index == 0, f"speech part {context.recording_id} split into several chunks"
        return TranscriptionResult(segments=(TranscriptSegment(0, context.duration_ms, self.texts[context.recording_id]),))


class HourBatch:
    def __init__(self, harness: Harness) -> None:
        self.h = harness
        self.script = TextByRecording()
        self.parts = _hour_parts()
        self.decoy_audio = wav_bytes(synth_samples(SPEECH_LAYOUT, seed=6999))
        self.receipts: dict[int, dict[str, Any]] = {}
        self.recording_ids: dict[int, str] = {}

    def post(self, audio: bytes, *, recorded_at: datetime, filename: str) -> Any:
        form = {"model": "whisper-1", "response_format": "verbose_json", "source": "auday",
                "recorded_at": recorded_at.isoformat()}
        return self.h.client.post(INTAKE, headers={**self.h.auth("ingest"), **ASYNC_HEADER}, data=form,
                                  files={"file": (filename, audio, "audio/wav")})

    def send(self, part: Part) -> dict[str, Any]:
        response = self.post(part.audio, recorded_at=part.recorded_at, filename=part.filename)
        assert response.status_code == 202, (part.number, response.text)
        assert response.headers["Cache-Control"] == "no-store"
        return response.json()

    def status(self, task_id: str) -> dict[str, Any]:
        response = self.h.client.post(f"{JOBS}/{task_id}/status")  # no wait_seconds: answers at once, no sleep
        assert response.status_code == 200, response.text
        return response.json()

    def result(self, receipt: dict[str, Any]) -> dict[str, Any]:
        response = self.h.client.get(f"{JOBS}/{receipt['task_id']}/result",
                                     headers={**self.h.auth("ingest"), "X-Auday-Result-Token": receipt["result_token"]})
        assert response.status_code == 200, (receipt["task_id"], response.text)
        return response.json()

    def jobs(self) -> list[dict[str, Any]]:
        response = self.h.get("/v1/admin/jobs", scope="admin", limit=200)
        assert response.status_code == 200, response.text
        return response.json()["jobs"]

    def recordings_on(self, day: str) -> list[dict[str, Any]]:
        response = self.h.get("/v1/recordings", from_date=day, to_date=day, limit=100)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["next_offset"] is None
        return body["recordings"]


@pytest.fixture
def batch(settings: Settings, clock: FrozenClock, tmp_path: Path) -> Iterator[HourBatch]:
    key_file = tmp_path / "auday-result.key"
    key_file.touch(mode=0o600)
    key_file.write_text(secrets.token_hex(32) + "\n", encoding="ascii")
    # Sync mode stays on as in an Auday deployment (headerless Connect & Save). The status/result rate limit is
    # raised to its documented ceiling (100/s, burst 200) because this test reads 19 tasks several times within
    # well under a second; the default 10/s would answer 429 by design, which is not what this test is about.
    hour_settings = dataclasses.replace(settings, auday_sync_enabled=True, auday_async_enabled=True,
                                        auday_async_requests_per_second=100.0)
    app = create_app(hour_settings, clock=clock, env={KEY_FILE_ENV: str(key_file)})
    conn = connect(hour_settings.db_path)
    try:
        tokens = {s: create_token(conn, name=f"hour-{s}", scope=s, now_ms=to_ms(clock()))[1] for s in SCOPES}
    finally:
        conn.close()
    with TestClient(app) as client:
        harness = Harness(settings=hour_settings, clock=clock, client=client, tokens=tokens)
        try:
            yield HourBatch(harness)
        finally:
            for worker in harness.workers:
                worker.close()


def test_hour_of_parts_survives_worker_handover_and_resends_without_gaps_or_repeats(
    batch: HourBatch, clock: FrozenClock
) -> None:
    h = batch.h
    parts = batch.parts
    speech_parts = [p for p in parts if p.speech]
    assert parts[0].recorded_at.isoformat() == "2026-12-01T10:00:00+09:00"
    assert parts[-1].recorded_at.isoformat() == "2026-12-01T10:59:30+09:00"
    assert len(speech_parts) == 15 and len({p.audio for p in parts}) == PART_COUNT

    # --- 1. Queue the whole hour (plus the previous-day decoy) before any worker exists ----------------------
    for part in parts:
        batch.receipts[part.number] = batch.send(part)
        clock.advance(seconds=1)  # Auday uploads parts one after another, not in the same millisecond
    decoy_response = batch.post(batch.decoy_audio, recorded_at=DECOY_RECORDED_AT,
                                filename="auday-20261130-235930-decoy.wav")
    assert decoy_response.status_code == 202, decoy_response.text
    decoy_receipt = decoy_response.json()

    all_receipts = [*batch.receipts.values(), decoy_receipt]
    assert len({r["task_id"] for r in all_receipts}) == PART_COUNT + 1, "every original needs its own receipt"
    for part in parts:
        receipt = batch.receipts[part.number]
        assert receipt["duration_seconds"] == PART_SECONDS, (part.number, receipt["task_id"])
        assert batch.status(receipt["task_id"]) == {
            "state": "queued", "processed_seconds": 0.0, "duration_seconds": PART_SECONDS,
        }, f"part {part.number} recorded {part.recorded_at.isoformat()} receipt {receipt['task_id']} not queued"
    jobs = batch.jobs()
    assert len(jobs) == PART_COUNT + 1 and {j["status"] for j in jobs} == {"queued"}

    # The trusted source time came from recorded_at, not from the receive time (2026-12-01T03:00Z onwards).
    hour_recordings = batch.recordings_on(RECORDING_DATE)
    assert len(hour_recordings) == PART_COUNT
    by_source_start = {r["recording_time"]["source_start"]: r for r in hour_recordings}
    for part in parts:
        recording = by_source_start[part.utc_iso]
        assert recording["recording_time"]["trust"] == "trusted"
        assert recording["recording_time"]["basis"] == "client_recorded_at"
        assert recording["recording_time"]["source_utc_offset"] == "+09:00"
        assert recording["source"] == "auday" and recording["status"] == "queued"
        batch.recording_ids[part.number] = recording["recording_id"]
        batch.script.texts[recording["recording_id"]] = part.text
    [decoy_recording] = batch.recordings_on(PREVIOUS_DATE)
    assert decoy_recording["recording_time"]["source_start"] == "2026-11-30T14:59:30.000Z"
    batch.script.texts[decoy_recording["recording_id"]] = DECOY_TEXT
    assert len(set(batch.recording_ids.values()) | {decoy_recording["recording_id"]}) == PART_COUNT + 1

    # --- 2. First worker finishes a bounded subset, then goes away ------------------------------------------
    first_provider = FakeTranscriptionProvider(script=batch.script)
    first_worker = h.make_worker(provider=first_provider)
    for _ in range(FIRST_WORKER_JOBS):
        assert first_worker.run_once()
    first_worker.close()

    states = {p.number: batch.status(batch.receipts[p.number]["task_id"])["state"] for p in parts}
    done_first = sorted(n for n, s in states.items() if s == "completed")
    still_queued = sorted(n for n, s in states.items() if s == "queued")
    assert len(done_first) == FIRST_WORKER_JOBS and len(still_queued) == PART_COUNT - FIRST_WORKER_JOBS, states
    first_calls = Counter(c.recording_id for c in first_provider.calls)
    assert set(first_calls.values()) <= {1}
    assert set(first_calls) == {batch.recording_ids[n] for n in done_first if parts[n - 1].speech}

    # --- 3. Transport resends of one processed and one queued speech part: same receipt, no new work --------
    processed_resend = next(parts[n - 1] for n in done_first if parts[n - 1].speech)
    queued_resend = next(parts[n - 1] for n in still_queued if parts[n - 1].speech)
    jobs_before_resend = {j["job_id"]: j for j in batch.jobs()}
    for part in (processed_resend, queued_resend):
        again = batch.send(part)
        assert again == batch.receipts[part.number], (
            f"resend of part {part.number} recorded {part.recorded_at.isoformat()} must return receipt "
            f"{batch.receipts[part.number]['task_id']}"
        )
    assert {j["job_id"]: j for j in batch.jobs()} == jobs_before_resend, "a resend created or touched a job"
    assert batch.status(batch.receipts[processed_resend.number]["task_id"])["state"] == "completed"
    assert batch.status(batch.receipts[queued_resend.number]["task_id"])["state"] == "queued"
    assert len(batch.recordings_on(RECORDING_DATE)) == PART_COUNT

    # --- 4. A fresh worker against the same archive finishes the rest --------------------------------------
    second_provider = FakeTranscriptionProvider(script=batch.script)
    second_worker = h.make_worker(provider=second_provider)
    assert Harness.drain(second_worker) == PART_COUNT + 1 - FIRST_WORKER_JOBS

    # Exactly one provider call per speech-positive original (and the decoy), none for silence, none twice.
    all_calls = Counter(c.recording_id for c in [*first_provider.calls, *second_provider.calls])
    expected_calls = {batch.recording_ids[p.number] for p in speech_parts} | {decoy_recording["recording_id"]}
    assert set(all_calls) == expected_calls and set(all_calls.values()) == {1}
    assert not set(first_calls) & {c.recording_id for c in second_provider.calls}

    jobs = batch.jobs()
    assert len(jobs) == PART_COUNT + 1
    every_recording = set(batch.recording_ids.values()) | {decoy_recording["recording_id"]}
    assert Counter(j["recording_id"] for j in jobs) == Counter(every_recording), "one job per original"
    assert {(j["status"], j["attempts"]) for j in jobs} == {("succeeded", 1)}

    # --- 5. Native async retrieval: one result per original, in the source order of the hour --------------
    for part in parts:
        receipt = batch.receipts[part.number]
        where = f"part {part.number} recorded {part.recorded_at.isoformat()} receipt {receipt['task_id']}"
        assert batch.status(receipt["task_id"]) == {
            "state": "completed", "processed_seconds": PART_SECONDS, "duration_seconds": PART_SECONDS,
        }, where
        body = batch.result(receipt)
        if not part.speech:
            assert body == {"text": "", "segments": []}, where
            continue
        assert body["text"] == part.text, where
        [segment] = body["segments"]
        assert segment["text"] == part.text, where
        assert 0.0 <= segment["start"] <= 0.5 and 1.3 <= segment["end"] <= PART_SECONDS, (where, segment)

    for part in parts:  # per-recording transcript through the read API, the same one-segment-per-part rule
        response = h.get(f"/v1/recordings/{batch.recording_ids[part.number]}/segments")
        assert response.status_code == 200, response.text
        assert [s["text"] for s in response.json()["segments"]] == ([part.text] if part.speech else []), part.number

    # --- 6. Normal read-only /v1/search: the whole hour, once each, cited and dated -----------------------
    assert h.get("/v1/search", scope="ingest", q=SEARCH_TERM).status_code == 403  # the uploader cannot read

    day = h.search(SEARCH_TERM, from_date=RECORDING_DATE, to_date=RECORDING_DATE, limit=100, include_person="true")
    assert day["next_offset"] is None
    results = day["results"]
    # Default order is newest trusted recording first, so the hour comes back exactly reversed: any gap,
    # repeat or misattributed timestamp breaks this equality.
    assert [r["snippet"] for r in results] == [p.text for p in reversed(speech_parts)]
    assert DECOY_TEXT not in {r["snippet"] for r in results}, f"{PREVIOUS_DATE} leaked into {RECORDING_DATE}"
    for result, part in zip(results, reversed(speech_parts)):
        recording_id = batch.recording_ids[part.number]
        citation = result["citation"]
        where = f"part {part.number} recorded {part.recorded_at.isoformat()} receipt {batch.receipts[part.number]['task_id']}"
        assert citation["recording_id"] == recording_id, where
        assert citation["ref"] == (
            f"agentch:{recording_id}/segments/{citation['segment_id']}@{citation['start_ms']}-{citation['end_ms']}ms"
        ), where
        assert 0 <= citation["start_ms"] < citation["end_ms"] <= PART_SECONDS * 1000, where
        assert result["time_basis"] == "device_recorded_at", where
        spoken_at = datetime.fromisoformat(result["spoken_at"].replace("Z", "+00:00"))
        assert part.recorded_at <= spoken_at < part.recorded_at + timedelta(seconds=PART_SECONDS), (where, spoken_at)
        assert spoken_at.astimezone(JST).date().isoformat() == RECORDING_DATE, where
        assert spoken_at == part.recorded_at + timedelta(milliseconds=citation["start_ms"]), where
        # No speaker was confirmed by an admin, so no name may surface anywhere in the result.
        assert result["speaker"]["display_name"] is None and result["speaker"]["relation_to_owner"] == "unknown", where
        assert result["confirmed_person"] is None, where
        assert result["chunk_speaker"] is None, where

    # The decoy really matches the term; only the date window keeps it out.
    previous = h.search(SEARCH_TERM, from_date=PREVIOUS_DATE, to_date=PREVIOUS_DATE, limit=100)
    assert [r["snippet"] for r in previous["results"]] == [DECOY_TEXT]
    assert previous["results"][0]["citation"]["recording_id"] == decoy_recording["recording_id"]
    unfiltered = h.search(SEARCH_TERM, limit=100)
    assert [r["snippet"] for r in unfiltered["results"]] == [p.text for p in reversed(speech_parts)] + [DECOY_TEXT]

    # Each planted line is found exactly once (no duplicated segment hiding behind the ordering check).
    for part in speech_parts:
        exact = h.search(part.text, from_date=RECORDING_DATE, to_date=RECORDING_DATE)
        assert [r["citation"]["recording_id"] for r in exact["results"]] == [batch.recording_ids[part.number]], part.number

    # Reads, repeated results and searches never transcribed anything again.
    assert len(first_provider.calls) + len(second_provider.calls) == len(expected_calls)
