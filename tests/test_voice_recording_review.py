"""Generated tones only. Real archive, witness, encrypted store and pilot CLI, no real models or people."""

from dataclasses import replace

import pytest
import test_voice_reference_probe as probe
from test_voice_reference_enrollment import SPEC
from test_voice_reference_intents import _admin, _execute, _link, _rows, _segment
from test_voice_reference_pilot_cli import CONSENT, REF_1, REF_2, STOP, _initialized, pilot  # noqa: F401

from agentch.diarization import DiarizationTurn


class Backend:
    spec = SPEC

    def __init__(self):
        self.calls = 0

    def embed(self, waveform):
        self.calls += 1
        # Two separate examples near the same direction, then a probe between them.
        jitter = {1: 0.12, 2: -0.12}.get(self.calls, 0.0)
        return [1.0, jitter] + [0.0] * (SPEC.dimension - 2)


class Detector:
    def __init__(self):
        self.calls = 0
        self.overlap = False
        self.during = None

    def detect(self, pcm):
        self.calls += 1
        if self.during is not None:
            self.during()
        turns = [DiarizationTurn(0, pcm.duration_ms, 0)]
        if self.overlap:
            turns.append(DiarizationTurn(500, 700, 1))
        return turns


@pytest.fixture(autouse=True)
def varied_volume(monkeypatch):
    speech = [(1500, 0.035), (4500, 0.3)]
    monkeypatch.setattr(probe, "LONG_PARTS", [(1000, 0.0), *speech, (3000, 0.0), *speech, (1000, 0.0)])


def review(pilot, *args):
    return pilot.pilot("review-recording", "--recording-id", pilot.recordings[2], *args)


def train(pilot, *, second=True):
    backend, detector = Backend(), Detector()
    pilot.deps = replace(pilot.deps, backend_factory=lambda model: backend,
                         review_factory=lambda settings, model: (backend, detector))
    _initialized(pilot)
    assert pilot.authorize("--subject-consented")[0] == 0
    assert pilot.enroll("first", REF_1)[0] == 0
    if second:
        assert pilot.enroll("second", REF_2)[0] == 0
    return backend, detector


def correct(pilot, index=2):
    rid = pilot.recordings[index]
    sid = _segment(pilot.harness, rid, "A")[0]
    response = _admin(pilot.harness, "POST", f"/v1/admin/recordings/{rid}/segments/{sid}/corrections",
                      json={"text": "訂正したテスト用の発言です。"})
    assert response.status_code in (200, 201)


def test_review_next_recording_uses_confirmed_examples_without_writing_speakers_or_new_examples(pilot):
    backend, detector = train(pilot)
    rid = pilot.recordings[2]
    first, second = [_segment(pilot.harness, rid, label) for label in ("A", "B")]
    code, page, error = review(pilot, "--limit", "1")
    assert code == 0 and not error
    assert page["requires_human_confirmation"] is True and page["calibrated"] is False
    assert page["recording_id"] == rid and page["recording_start"] is not None
    assert page["source_version"].startswith("tfv_")
    assert page["windows"] == [{
        "segment_id": first[0], "start_ms": first[1], "end_ms": first[2],
        "state": "candidate", "candidate_person_id": pilot.person["person_id"],
    }]
    last = review(pilot, "--cursor", page["next_cursor"])[1]
    assert last["windows"][0]["segment_id"] == second[0] and last["next_cursor"] is None
    assert detector.calls == 2 and backend.calls == 4
    assert _rows(pilot.harness, "SELECT label FROM recording_speaker_people WHERE recording_id=?", rid) == []
    assert _rows(pilot.harness, "SELECT label FROM voice_reference_intents WHERE recording_id=?", rid) == []
    assert pilot.store_rows("SELECT COUNT(*) FROM vrs_envelopes") == [(2,)]
    assert all(word not in repr(page) for word in ("Synthetic Person", "path", "score", "vector", "token"))


def test_review_unlabelled_segments_does_not_infer_person_or_task_ownership_from_a_slot(pilot):
    train(pilot)
    rid = pilot.recordings[2]
    _execute(pilot.harness, "UPDATE segments SET speaker_label = NULL WHERE recording_id = ?", rid)
    page = review(pilot)[1]
    assert all(w["state"] == "candidate" for w in page["windows"])
    assert _rows(pilot.harness, "SELECT speaker_label FROM segments WHERE recording_id = ?", rid) == [(None,), (None,)]


def test_overlapping_voices_and_a_single_example_never_produce_a_candidate(pilot):
    backend, detector = train(pilot, second=False)
    assert all(w["state"] == "unknown" for w in review(pilot)[1]["windows"])
    calls = backend.calls
    detector.overlap = True
    page = review(pilot)[1]
    assert all(w["state"] == "unknown" and w["candidate_person_id"] is None for w in page["windows"])
    assert calls == backend.calls


def test_a_confirmed_slot_takes_precedence_and_its_person_is_not_proposed_for_another_slot(pilot):
    _, detector = train(pilot)
    _link(pilot.harness, pilot.recordings[2], "A", pilot.person["person_id"])
    first, second = review(pilot)[1]["windows"]
    assert first["state"] == "manual" and first["candidate_person_id"] is None
    assert second["state"] == "unknown" and second["candidate_person_id"] is None
    assert detector.calls == 1


def test_a_correction_invalidates_the_cursor_and_a_change_during_inference_discards_the_whole_page(pilot):
    _, detector = train(pilot)
    cursor = review(pilot, "--limit", "1")[1]["next_cursor"]
    correct(pilot)
    code, result, _ = review(pilot, "--cursor", cursor)
    assert code == 1 and result == {"ok": False, "code": "stale_cursor"}
    assert detector.calls == 1
    detector.during = lambda: _execute(pilot.harness, "UPDATE recording_speakers SET is_self=1 "
                                       "WHERE recording_id=? AND label='A'", pilot.recordings[2])
    assert review(pilot)[1] == {"ok": False, "code": "authorization_changed"}


def test_expiry_during_detection_withholds_all_candidates_and_blocks_the_next_read(pilot):
    _, detector = train(pilot)
    detector.during = lambda: pilot.harness.clock.advance(days=11)
    assert review(pilot)[1] == {"ok": False, "code": "authorization_changed"}
    assert detector.calls == 1
    assert review(pilot)[1] == {"ok": False, "code": "audio_expired"}


def test_corrected_enrollment_and_revoked_consent_cannot_be_reused(pilot):
    train(pilot)
    assert review(pilot)[1]["windows"][0]["state"] == "candidate"
    correct(pilot, 0)
    assert review(pilot)[1] == {"ok": False, "code": "references_unavailable"}
    assert pilot.pilot("revoke-consent", "--consent-id", CONSENT, "--confirm-consent", CONSENT,
                       "--stop-id", STOP)[0] == 0
    assert all(w["state"] == "unknown" for w in review(pilot)[1]["windows"])
    assert pilot.store_rows("SELECT COUNT(*) FROM vrs_envelopes") == [(0,)]


@pytest.mark.parametrize("args", [("--limit", "0"), ("--limit", "33"), ("--cursor", "garbage")])
def test_bad_review_request_refuses_before_opening_keys_or_models(pilot, args):
    code, result, error = review(pilot, *args)
    assert code == 2 and result is None and "review" in error and "garbage" not in error


def test_optional_review_refuses_without_local_diarization(pilot):
    _initialized(pilot)
    code, result, error = review(pilot)
    assert code == 2 and result is None and "diariz" in error
    assert str(pilot.root) not in error


def test_erasure_invalidates_next_page_and_never_replays_a_previous_candidate(pilot):
    from test_transcript_feed import _erase_segment, _erase_transcript

    train(pilot)
    rid = pilot.recordings[2]
    page = review(pilot, "--limit", "1")[1]
    first_id = page["windows"][0]["segment_id"]
    _erase_segment(pilot.harness, rid, first_id)
    assert review(pilot, "--cursor", page["next_cursor"])[1] == {"ok": False, "code": "stale_cursor"}
    assert all(w["segment_id"] != first_id for w in review(pilot)[1]["windows"])
    _erase_transcript(pilot.harness, rid)
    assert review(pilot)[1] == {"ok": False, "code": "recording_not_ready"}


def test_detector_failure_stops_before_returning_a_partial_page(pilot):
    from agentch.diarization import DiarizationError

    backend, detector = train(pilot)

    def fail_on_second():
        if detector.calls == 2:
            raise DiarizationError("path that must never appear")

    detector.during = fail_on_second
    code, result, stderr = review(pilot)
    assert code == 1 and result == {"ok": False, "code": "screen_unavailable"} and stderr == ""
    assert backend.calls == 3


def test_unattested_audio_cannot_be_substituted_for_a_verified_source(pilot):
    backend, detector = train(pilot)
    rid = pilot.recordings[2]
    _execute(pilot.harness, "DELETE FROM chunk_block_commitments WHERE chunk_id IN "
             "(SELECT id FROM chunks WHERE recording_id=?)", rid)
    assert review(pilot)[1] == {"ok": False, "code": "source_unattested"}
    assert backend.calls == 2 and detector.calls == 0


def test_long_unlabelled_recording_paginates_with_no_gaps_on_the_original_clock(pilot):
    from conftest import WaveDecoder, synth_samples, wav_bytes
    from test_streaming_worker import WaveBlockSource
    from agentch.providers import FakeTranscriptionProvider
    from agentch.storage import AudioStore
    from agentch.worker import Worker

    _, detector = train(pilot)
    harness = pilot.harness
    worker = Worker(
        settings=replace(harness.settings, wav_block_commitments_enabled=True),
        store=AudioStore(harness.settings.audio_dir), decoder=WaveDecoder(),
        provider=FakeTranscriptionProvider(), clock=harness.clock, block_source=WaveBlockSource(),
    )
    harness.workers.append(worker)
    samples = synth_samples([(5000, 0.0)] + [(600, 0.035), (2400, 0.3)] * 101, seed=414)
    rid = harness.upload_ok(wav_bytes(samples))
    harness.drain(worker)
    pilot.recordings = (*pilot.recordings[:2], rid)
    [(sid, start, end, label)] = _rows(harness, "SELECT id,start_ms,end_ms,speaker_label FROM segments "
                                       "WHERE recording_id=?", rid)
    assert label is None and start > 4000 and end > 300000
    page = review(pilot, "--limit", "4")[1]
    assert page["recording_start"] is None  # no receipt-time substitution
    windows = page["windows"]
    while page["next_cursor"]:
        page = review(pilot, "--limit", "4", "--cursor", page["next_cursor"])[1]
        windows.extend(page["windows"])
        assert len(windows) <= 21
    assert len(windows) == 21 and detector.calls == 21
    assert windows[0]["start_ms"] == start and windows[-1]["end_ms"] == end
    assert all(a["end_ms"] == b["start_ms"] for a, b in zip(windows, windows[1:]))
    assert all(w["segment_id"] == sid and 3000 <= w["end_ms"] - w["start_ms"] <= 15000 for w in windows)
    assert all(w["candidate_person_id"] == pilot.person["person_id"] for w in windows)
