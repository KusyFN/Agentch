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
from scripts.evaluate_speaker_screen import _EMBEDDING, _PROBES, _REFERENCE, _SEGMENTATION, _render


def test_real_local_review_of_a_different_synthetic_phrase_then_revoke(pilot, monkeypatch, tmp_path):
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
    for text, rate in [*zip(_REFERENCE, (170, 170), strict=True), (_PROBES[-1], 185)]:
        samples = _render(tmp_path, "Kyoko", text, rate)
        recordings.append(harness.upload_ok(wav_bytes(samples), recorded_at="2026-11-30T11:00:00+09:00"))
    harness.drain(worker)
    pilot.recordings = tuple(recordings)
    for intent, rid in zip(("first", "second"), recordings[:2], strict=True):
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
    assert pilot.enroll("first", REF_1)[0] == 0
    assert pilot.enroll("second", REF_2)[0] == 0
    query = ("review-recording", "--recording-id", recordings[2])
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
