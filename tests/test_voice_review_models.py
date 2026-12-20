"""Optional end-to-end check on generated Japanese speech. No real user, recording or network."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("AGENTCH_EVAL_SPEAKER_CLI") != "1",
    reason="opt-in macOS synthetic speech and both pinned local models",
)

from conftest import WaveDecoder, wav_bytes
from test_speakers_and_tasks import SequenceDiarizer
from test_streaming_worker import WaveBlockSource
from test_voice_reference_intents import _body, _grant, _link, _segment
from test_voice_reference_pilot_cli import CONSENT, REF_1, REF_2, STOP, _initialized, pilot  # noqa: F401

from agentch.config import VadSettings
from agentch.providers import FakeTranscriptionProvider
from agentch.storage import AudioStore
from agentch.voice_reference_pilot import PilotDependencies
from agentch.worker import Worker
from scripts.evaluate_reference_coverage import REFERENCE_COUNTS, REFERENCE_LINES
from scripts.evaluate_speaker_screen import _EMBEDDING, _PROBES, _SEGMENTATION, _render


def _enroll(pilot, monkeypatch, tmp_path, reference_count: int) -> None:
    if reference_count not in REFERENCE_COUNTS:
        raise ValueError(f"use one of these synthetic reference counts: {REFERENCE_COUNTS}")
    segmentation = Path(os.environ["AGENTCH_EVAL_SEGMENTATION_MODEL"])
    embedding = Path(os.environ["AGENTCH_EVAL_EMBEDDING_MODEL"])
    for path, expected in ((segmentation, _SEGMENTATION), (embedding, _EMBEDDING)):
        with path.open("rb") as model:
            assert hashlib.file_digest(model, "sha256").hexdigest() == expected
    harness = pilot.harness
    worker = Worker(
        settings=replace(harness.settings, wav_block_commitments_enabled=True,
                         vad=VadSettings(mode="preserve", max_chunk_ms=300000)),
        store=AudioStore(harness.settings.audio_dir), decoder=WaveDecoder(),
        provider=FakeTranscriptionProvider(), clock=harness.clock, block_source=WaveBlockSource(),
        diarizer=SequenceDiarizer(["one"]),
    )
    harness.workers.append(worker)
    recordings = []
    for text, rate in [*REFERENCE_LINES[:reference_count], (_PROBES[-1], 185)]:
        samples = _render(tmp_path, "Kyoko", text, rate)
        recordings.append(harness.upload_ok(wav_bytes(samples), recorded_at="2026-11-30T11:00:00+09:00"))
    harness.drain(worker)
    # Keep the CLI fixture's two examples and held-out query separate from extra enrollment clips.
    pilot.recordings = (recordings[0], recordings[1], recordings[-1])
    intents = ["first", "second", *(f"extra-{i}" for i in range(3, reference_count + 1))]
    for intent, rid in zip(intents, recordings[:-1], strict=True):
        _link(harness, rid, "A", pilot.person["person_id"])
        _, start, end = _segment(harness, rid, "A")
        body = _body(harness, rid, "A", pilot.person, offset_cs=0, length_cs=end // 10 - (start + 9) // 10)
        pilot.intents[intent] = _grant(harness, body)["intent_id"]

    monkeypatch.setenv("AGENTCH_DIARIZER", "sherpa-onnx")
    monkeypatch.setenv("AGENTCH_DIARIZER_SEGMENTATION_MODEL", str(segmentation))
    monkeypatch.setenv("AGENTCH_DIARIZER_EMBEDDING_MODEL", str(embedding))
    pilot.write_config(pilot.config(embedding_model={"path": str(embedding), "sha256": _EMBEDDING}))
    pilot.deps = PilotDependencies(clock=harness.clock)
    _initialized(pilot)
    assert pilot.authorize("--subject-consented")[0] == 0
    reference_ids = [REF_1, REF_2, *("vrr_" + f"a{i}" * 16 for i in range(3, reference_count + 1))]
    for intent, reference_id in zip(intents, reference_ids, strict=True):
        assert pilot.enroll(intent, reference_id)[0] == 0
    assert pilot.store_rows("SELECT COUNT(*) FROM vrs_envelopes") == [(reference_count,)]


def test_real_local_review_of_a_different_synthetic_phrase_then_revoke(pilot, monkeypatch, tmp_path):
    _enroll(pilot, monkeypatch, tmp_path, 2)
    query = ("review-recording", "--recording-id", pilot.recordings[2])
    code, result, error = pilot.pilot(*query)
    assert code == 0 and not error and len(result["windows"]) == 1
    window = result["windows"][0]
    assert window["state"] == "candidate" and window["candidate_person_id"] == pilot.person["person_id"]
    assert result["calibrated"] is False and result["requires_human_confirmation"] is True
    assert pilot.pilot("revoke-consent", "--consent-id", CONSENT, "--confirm-consent", CONSENT,
                       "--stop-id", STOP)[0] == 0
    code, after, _ = pilot.pilot(*query)
    assert code == 0 and after["windows"][0]["state"] == "unknown"
    assert after["windows"][0]["candidate_person_id"] is None
    assert pilot.store_rows("SELECT COUNT(*) FROM vrs_envelopes") == [(0,)]


@pytest.mark.skipif(not os.environ.get("AGENTCH_EVAL_LONG_REVIEW_HOURS"), reason="opt-in long Japanese timeline")
def test_restarting_local_review_of_generated_japanese_speech(pilot, monkeypatch, tmp_path):
    """Stop after an uncommitted page. Reopen the same authorized sources in a fresh process."""
    import json
    from collections import Counter
    from contextlib import closing
    from datetime import timedelta

    from test_voice_reference_intents import _rows
    from voice_long_benchmark import PAGE_SIZE, generate_timeline, measure

    from agentch.auth import create_token
    from agentch.db import connect
    from agentch.intake import IntakeRequest, register_upload, stage_upload
    from agentch.timeutil import to_ms

    reference_count = int(os.environ.get("AGENTCH_EVAL_REVIEW_REFERENCES", "2"))
    _enroll(pilot, monkeypatch, tmp_path, reference_count)
    hours = int(os.environ["AGENTCH_EVAL_LONG_REVIEW_HOURS"])
    source = generate_timeline(tmp_path, hours)
    harness = pilot.harness
    store = AudioStore(harness.settings.audio_dir)
    now = harness.clock()
    with closing(connect(harness.settings.db_path)) as conn:
        token_id, _ = create_token(conn, name="generated fixture", scope="ingest", now_ms=to_ms(now))
        with source.open("rb") as handle:
            staged = stage_upload(handle, store, harness.settings.max_upload_bytes)
        when = (now - timedelta(hours=hours)).isoformat()
        request = IntakeRequest("manual", token_id, None, when, source.name, None)
        rid = register_upload(conn, store, harness.settings, staged, request, to_ms(now)).recording_id
    worker = measure(pilot, rid, "transcribe")
    [(duration, retained, state)] = _rows(
        harness, "SELECT duration_ms, speech_ms, status FROM recordings WHERE id=?", rid,
    )
    assert state == "transcribed" and duration == hours * 3600000
    segments = _rows(harness, "SELECT id, start_ms, end_ms FROM segments WHERE recording_id=? ORDER BY id", rid)
    assert worker["calls"] == len(segments)
    first = measure(pilot, rid, "interrupt")
    second = measure(pilot, rid, "resume", first["cursor"])
    replayed = [w[:3] for w in second["committed"][:PAGE_SIZE]]
    assert len(replayed) == PAGE_SIZE and replayed == first["lost"]
    delivered = first["committed"] + second["committed"]
    assert [tuple(w[:3]) for w in delivered] == segments
    # One utterance per minute, including the final quiet line of each cycle.
    assert [w[1] // 60000 for w in delivered] == list(range(60 * hours))
    counts = Counter(w[3] for w in delivered)
    assert not counts["manual"]
    # Only the first four lines of each cycle are clean examples of the enrolled voice.
    # Lines 5–8 are other voices, line 9 is mixed, and line 10 is the deliberately quiet voice.
    proposed = Counter((w[1] // 60000) % 10 for w in delivered if w[3] == "candidate")
    false_ids = sum(proposed[i] for i in range(4, 9))
    missed_clean = 24 * hours - sum(proposed[i] for i in range(4))
    assert _rows(harness, "SELECT COUNT(*) FROM recording_speaker_people WHERE recording_id=?", rid) == [(0,)]
    assert pilot.store_rows("SELECT COUNT(*) FROM vrs_envelopes") == [(reference_count,)]
    report = {
        "references": reference_count,
        "hours": hours, "retained_ms": retained, "worker": worker, "delivered": len(delivered),
        "states": counts, "page_recomputed": len(replayed),
        "repeated_delivery": len(delivered) - len({w[0] for w in delivered}),
        "missed_clean": missed_clean, "false_ids": false_ids, "quiet_candidates": proposed[9],
        "review_seconds": [first["seconds"], second["seconds"]],
        "review_peak_mib": [first["peak_mib"], second["peak_mib"]],
        "last_end_ms": delivered[-1][2],
    }
    with pilot.capsys.disabled():
        print("generated_review", json.dumps(report, sort_keys=True), flush=True)
    assert false_ids == 0 and proposed[9] == 0
