"""SYNTHETIC-only acceptance tests for the pilot's read-only chunk-hint query (Issue #66).

``agentch voice-reference-pilot chunk-hint-candidate`` embeds one span under ONE exact chunk-local provider speaker
hint (recording + chunk index + ordinal) and proposes at most one confirmed person for that one segment.

Everything is synthetic and isolated under ``tmp_path``: recordings are tones (220 Hz "voice X", 330 Hz "voice Y")
processed by the real streaming worker with block commitments on; the diarized cloud provider is the real OpenAI
adapter on ``httpx.MockTransport`` with scripted ``diarized_json`` bodies (no network, fake key); the embedding
backend is a test-only stand-in that tells the two tones apart; people have placeholder names. No real voice,
recording, model, key, setting default or provider call is used.

The acceptance case: the query recording has two chunks. In chunk 0 voice X speaks first and voice Y second; in
chunk 1 the order is swapped. The provider labels the first speaker of EACH request "A", so both ``c0-s1`` and
``c1-s1`` exist with equal raw label and equal ordinal but different voices. The query must propose X for ``c0-s1``
and Y for ``c1-s1``, never carry one chunk's answer to the other, and write nothing.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

if os.environ.get("AGENTCH_REQUIRE_VOICE_REFERENCES") == "1":
    import cryptography.hazmat.primitives.ciphers.aead  # noqa: F401  (fail, never skip, when required)
else:
    pytest.importorskip("cryptography.hazmat.primitives.ciphers.aead")

from conftest import SAMPLE_RATE, Harness, WaveDecoder, texts_script, wav_bytes  # noqa: E402
from test_segment_erasure import _erase as erase_segment  # noqa: E402
from test_speakers_and_tasks import SequenceDiarizer  # noqa: E402
from test_streaming_worker import WaveBlockSource  # noqa: E402
from test_transcript_erasure import _confirm as confirm_erasure  # noqa: E402
from test_transcript_erasure import _token as erasure_token  # noqa: E402
from test_voice_reference_intents import (  # noqa: E402
    _admin,
    _body,
    _create_person,
    _enable,
    _execute,
    _grant,
    _link,
    _rows,
)
from test_voice_reference_pilot_cli import Pilot, _initialized  # noqa: E402

from agentch.config import OPENAI_DIARIZE_MODEL  # noqa: E402
from agentch.providers import FakeTranscriptionProvider, OpenAITranscriptionProvider  # noqa: E402
from agentch.storage import AudioStore  # noqa: E402
from agentch.timeutil import to_ms  # noqa: E402
from agentch.voice_match_preview import ExtractorSpec, SpanQuality, VoiceMatchInputError  # noqa: E402
from agentch.voice_reference_pilot import PilotDependencies  # noqa: E402
from agentch.voice_speaker_candidate import ChunkHintQuery, propose_chunk_hint_candidate  # noqa: E402
from agentch.worker import Worker  # noqa: E402

FAKE_KEY = "sk-test-not-a-real-key"
X_HZ, Y_HZ = 220.0, 330.0
DIM = 8
SPEC = ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="ce" * 32, dimension=DIM)
DIRECTIONS = {X_HZ: np.array([1.0, 1, 1, 1, 0, 0, 0, 0]), Y_HZ: np.array([0.0, 0, 0, 0, 1, 1, 1, 1])}
CONSENT_X = "vrc_" + "c7" * 16
CONSENT_Y = "vrc_" + "c8" * 16
STOP_X = "vst_" + "d7" * 16
REFS = {"x1": "vrr_" + "b1" * 16, "x2": "vrr_" + "b2" * 16, "y1": "vrr_" + "b3" * 16, "y2": "vrr_" + "b4" * 16}
# Every provider segment has the same words, so nothing but the ordinal can tell them apart.
SAME_TEXT = "了解です。"
# Two 10 s loud regions -> two chunks. The voice changes in the middle of each region, in swapped order.
QUERY_PARTS: list[tuple[int, float | None]] = [
    (1000, None), (5000, X_HZ), (5000, Y_HZ), (3000, None), (5000, Y_HZ), (5000, X_HZ), (1000, None),
]
TURNS_MS = (6000, 19000)  # where the voice changes inside chunk 0 and chunk 1, on the recording timeline
# One 4 s span well inside each provider segment of the query recording: (chunk index, ordinal) -> start ms.
SPAN_MS = 4000
SPANS = {(0, 1): 1500, (0, 2): 6500, (1, 1): 14500, (1, 2): 19500}
VOICE_OF = {(0, 1): X_HZ, (0, 2): Y_HZ, (1, 1): Y_HZ, (1, 2): X_HZ}


def source_parts(first_hz: float, second_hz: float) -> list[tuple[int, float | None]]:
    """Two 6 s loud regions -> two chunks; the source worker's diarizer labels them A (chunk 0) and B (chunk 1)."""
    return [(1000, None), (6000, first_hz), (3000, None), (6000, second_hz), (1000, None)]


def synth_voices(parts: list[tuple[int, float | None]], seed: int) -> np.ndarray:
    """(duration_ms, tone Hz or None for silence) parts over faint Gaussian noise, as 16-bit samples."""
    rng = np.random.default_rng(seed)
    pieces = []
    for duration_ms, hz in parts:
        count = SAMPLE_RATE * duration_ms // 1000
        t = np.arange(count) / SAMPLE_RATE
        tone = 0.3 * np.sin(2 * np.pi * hz * t) if hz is not None else np.zeros(count)
        pieces.append(tone + rng.normal(0.0, 0.0003, count))
    return np.clip(np.round(np.concatenate(pieces) * 32767), -32768, 32767).astype(np.int16)


class ToneVoiceBackend:
    """TEST-ONLY EmbeddingBackend: the direction of whichever tone dominates the span, plus a small jitter.

    ``during`` runs once, inside the next embed() call, while no database transaction is open.
    """

    def __init__(self) -> None:
        self.spec = SPEC
        self.during: Callable[[], None] | None = None
        self.heard: list[float] = []

    def embed(self, waveform: np.ndarray) -> object:
        if self.during is not None:
            hook, self.during = self.during, None
            hook()
        samples = np.asarray(waveform, dtype=np.float64)
        t = np.arange(samples.size) / SAMPLE_RATE
        power = {hz: abs(np.dot(samples, np.exp(-2j * np.pi * hz * t))) for hz in DIRECTIONS}
        voice = max(power, key=power.__getitem__)
        self.heard.append(voice)
        digest = hashlib.sha256(np.asarray(waveform, dtype="<f4").tobytes()).digest()
        jitter = (np.frombuffer(digest[:DIM], dtype=np.uint8) / 255.0 - 0.5) * 0.1
        return [float(value) for value in DIRECTIONS[voice] + jitter]


class SwappedSpeakersTransport:
    """Scripted diarized_json per request: chunk 0 is X then Y, chunk 1 is Y then X, each labeled "A" then "B".

    The turn is placed exactly where the synthetic voice changes, using the chunk bounds the worker registered.
    """

    def __init__(self, harness: Harness) -> None:
        self.harness = harness
        self.recording_id: str | None = None
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        index = self.calls
        self.calls += 1
        ((start_ms, end_ms),) = _rows(self.harness, "SELECT start_ms, end_ms FROM chunks WHERE recording_id = ? "
                                                    "AND chunk_index = ?", self.recording_id, index)
        turn_s, length_s = (TURNS_MS[index] - start_ms) / 1000, (end_ms - start_ms) / 1000
        body = {"text": f"{SAME_TEXT} {SAME_TEXT}", "segments": [
            {"start": 0.0, "end": turn_s, "text": SAME_TEXT, "speaker": "A"},
            {"start": turn_s, "end": length_s, "text": SAME_TEXT, "speaker": "B"},
        ]}
        return httpx.Response(200, json=body)


def _streaming_worker(harness: Harness, provider: Any, diarizer: Any = None) -> Worker:
    worker = Worker(
        settings=dataclasses.replace(harness.settings, wav_block_commitments_enabled=True),
        store=AudioStore(harness.settings.audio_dir),
        decoder=WaveDecoder(),
        provider=provider,
        diarizer=diarizer,
        clock=harness.clock,
        random_fraction=lambda: 1.0,
        block_source=WaveBlockSource(),
    )
    harness.workers.append(worker)
    return worker


@dataclasses.dataclass
class HintWorld:
    pilot: Pilot
    backend: ToneVoiceBackend
    query_recording: str
    person_x: dict[str, Any]
    person_y: dict[str, Any]

    @property
    def harness(self) -> Harness:
        return self.pilot.harness

    def hint(self, chunk_index: int, ordinal: int, start_ms: int | None = None,
             end_ms: int | None = None) -> tuple[int, dict[str, Any] | None, str]:
        start_ms = SPANS[(chunk_index, ordinal)] if start_ms is None else start_ms
        end_ms = start_ms + SPAN_MS if end_ms is None else end_ms
        return self.pilot.pilot("chunk-hint-candidate", "--recording-id", self.query_recording,
                                "--chunk-index", str(chunk_index), "--ordinal", str(ordinal),
                                "--start-cs", str(start_ms // 10), "--end-cs", str(end_ms // 10))

    def hinted_segment(self, chunk_index: int, ordinal: int) -> int:
        """The id of the one query segment carrying hint c<chunk_index>-s<ordinal>."""
        ((segment_id,),) = _rows(self.harness, """
            SELECT k.segment_id FROM segment_chunk_speakers AS k JOIN chunks AS c ON c.id = k.chunk_id
            WHERE k.recording_id = ? AND c.chunk_index = ? AND k.ordinal = ?""",
                                 self.query_recording, chunk_index, ordinal)
        return segment_id

    def chunk(self, chunk_index: int) -> tuple[int, int, int]:
        """(chunk id, start_ms, end_ms) of a query chunk."""
        return _rows(self.harness, "SELECT id, start_ms, end_ms FROM chunks WHERE recording_id = ? AND chunk_index = ?",
                     self.query_recording, chunk_index)[0]

    def archive_state(self) -> list[Any]:
        """Every archive fact a speaker decision could have written for the query recording."""
        rid = self.query_recording
        return [_rows(self.harness, sql, rid) for sql in (
            "SELECT id, speaker_label FROM segments WHERE recording_id = ? ORDER BY id",
            "SELECT label, speaker_id, display_name FROM recording_speakers WHERE recording_id = ? ORDER BY label",
            "SELECT * FROM recording_speaker_people WHERE recording_id = ?",
            "SELECT segment_id, chunk_id, ordinal, source FROM segment_chunk_speakers WHERE recording_id = ? "
            "ORDER BY segment_id",
            "SELECT counter FROM transcript_mutations WHERE recording_id = ?",
            "SELECT owner_label FROM task_candidates WHERE recording_id = ? ORDER BY id",
        )]


@pytest.fixture
def world(harness: Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
          capsys: pytest.CaptureFixture[str]) -> HintWorld:
    """Two locally diarized source recordings with confirmed, consented, enrolled references (X: r1 A + r2 B,
    Y: r1 B + r2 A) and one cloud-diarized query recording with swapped speaker order across its two chunks."""
    _enable(harness)
    texts: dict[str, list[str]] = {}
    source_worker = _streaming_worker(harness, FakeTranscriptionProvider(script=texts_script(texts)),
                                      SequenceDiarizer(["c1", "c2"]))
    sources = []
    for seed, (first_hz, second_hz) in ((811, (X_HZ, Y_HZ)), (812, (Y_HZ, X_HZ))):
        rid = harness.upload_ok(wav_bytes(synth_voices(source_parts(first_hz, second_hz), seed)),
                                recorded_at="2026-11-30T10:00:00+09:00")
        texts[rid] = ["一つ目の発言です。", "二つ目の発言です。"]
        sources.append(rid)
    harness.drain(source_worker)

    transport = SwappedSpeakersTransport(harness)
    provider = OpenAITranscriptionProvider(
        api_key=FAKE_KEY, model=OPENAI_DIARIZE_MODEL, base_url="https://transcription.invalid/v1", timeout_seconds=5,
        http_client=httpx.Client(transport=httpx.MockTransport(transport)),
    )
    query_recording = harness.upload_ok(wav_bytes(synth_voices(QUERY_PARTS, 813)),
                                        recorded_at="2026-11-30T11:00:00+09:00")
    transport.recording_id = query_recording
    harness.drain(_streaming_worker(harness, provider))
    assert transport.calls == 2, "one diarized request per chunk"
    stored = _rows(harness, """SELECT c.chunk_index, k.ordinal FROM segments AS s
                               JOIN segment_chunk_speakers AS k ON k.segment_id = s.id JOIN chunks AS c ON c.id = s.chunk_id
                               WHERE s.recording_id = ? ORDER BY s.start_ms""", query_recording)
    assert stored == [(0, 1), (0, 2), (1, 1), (1, 2)]
    assert _rows(harness, "SELECT COUNT(*) FROM recording_speakers WHERE recording_id = ?", query_recording) == [(0,)]

    person_x = _create_person(harness, "Synthetic Voice X")
    person_y = _create_person(harness, "Synthetic Voice Y")
    r1, r2 = sources
    for rid, label, person in ((r1, "A", person_x), (r2, "B", person_x), (r1, "B", person_y), (r2, "A", person_y)):
        _link(harness, rid, label, person["person_id"])
    intents = {
        "x1": _grant(harness, _body(harness, r1, "A", person_x))["intent_id"],
        "x2": _grant(harness, _body(harness, r2, "B", person_x))["intent_id"],
        "y1": _grant(harness, _body(harness, r1, "B", person_y))["intent_id"],
        "y2": _grant(harness, _body(harness, r2, "A", person_y))["intent_id"],
    }

    root = Path(os.path.realpath(tmp_path))
    for domain in ("store-domain", "witness-domain", "key-domain"):
        (root / domain).mkdir(mode=0o700)
    monkeypatch.setenv("AGENTCH_DATA_DIR", os.path.realpath(harness.settings.data_dir))
    monkeypatch.setenv("AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED", "1")
    backend = ToneVoiceBackend()
    deps = PilotDependencies(clock=harness.clock, backend_factory=lambda model: backend)
    pilot = Pilot(harness, root, (r1, r2, query_recording), person_x, person_y, intents, deps, capsys)
    pilot.write_config()
    _initialized(pilot)

    expires = (harness.clock() + timedelta(days=20)).isoformat()
    for consent, intent, person in ((CONSENT_X, "x1", person_x), (CONSENT_Y, "y1", person_y)):
        code, result, _ = pilot.pilot(
            "authorize-retention", "--consent-id", consent, "--person-id", person["person_id"],
            "--intent", intents[intent], "--confirm-intent", intents[intent], "--expires-at", expires,
            "--purpose", "retain_reference", "--purpose", "suggest_for_human_review", "--subject-consented")
        assert code == 0 and result["code"] == "allowed", result
    for name, consent in (("x1", CONSENT_X), ("x2", CONSENT_X), ("y1", CONSENT_Y), ("y2", CONSENT_Y)):
        code, result, _ = pilot.pilot("enroll", "--intent", intents[name], "--confirm-intent", intents[name],
                                      "--consent-id", consent, "--reference-id", REFS[name])
        assert code == 0 and result["code"] == "enrolled", (name, result)
    # The stand-in must have heard the voice each reference was linked to; otherwise the test proves nothing.
    assert backend.heard == [X_HZ, X_HZ, Y_HZ, Y_HZ]
    return HintWorld(pilot, backend, query_recording, person_x, person_y)


# --- acceptance: swapped A/B order across two chunks ----------------------------------------------------------------


def test_equal_label_and_ordinal_in_two_chunks_get_their_own_voice_and_nothing_is_written(world: HintWorld) -> None:
    before = world.archive_state()
    expected_person = {X_HZ: world.person_x["person_id"], Y_HZ: world.person_y["person_id"]}
    for (chunk_index, ordinal), voice in VOICE_OF.items():
        code, result, err = world.hint(chunk_index, ordinal)
        assert world.backend.heard[-1] == voice, "the query must embed the hinted segment's own audio"
        assert (code, err) == (0, "")
        assert result == {
            "ok": True, "code": "candidate", "hint_key": f"c{chunk_index}-s{ordinal}",
            "segment_id": world.hinted_segment(chunk_index, ordinal),
            "candidate_person_id": expected_person[voice],
            "requires_human_confirmation": True, "calibrated": False,
        }
    # c0-s1 and c1-s1 share the provider label "A" and the ordinal 1, yet they are different people.
    assert world.hint(0, 1)[1]["candidate_person_id"] != world.hint(1, 1)[1]["candidate_person_id"]
    # Review-only: no segment label, slot, link, owner or hint changed, and no transcript mutation was counted.
    assert world.archive_state() == before


def test_the_manual_slot_query_finds_no_slot_on_a_cloud_diarized_recording(world: HintWorld) -> None:
    start_cs = SPANS[(0, 1)] // 10
    code, result, _ = world.pilot.pilot("candidate", "--recording-id", world.query_recording, "--label", "A",
                                        "--start-cs", str(start_cs), "--end-cs", str(start_cs + SPAN_MS // 10))
    assert code == 1 and result["code"] == "slot_not_found"  # provider label "A" is never a recording slot


def test_a_text_revision_before_the_query_does_not_move_the_hint(world: HintWorld) -> None:
    # The provider reports grouping and words separately; only the grouping selects audio.
    segment_id = world.hinted_segment(1, 1)
    response = _admin(world.harness, "POST",
                      f"/v1/admin/recordings/{world.query_recording}/segments/{segment_id}/corrections",
                      json={"text": "別の言葉に直しました。"})
    assert response.status_code == 200, response.text
    assert world.hint(1, 1)[1]["candidate_person_id"] == world.person_y["person_id"]


# --- refusals: the hint is addressed exactly -------------------------------------------------------------------------


@pytest.mark.parametrize("argv, message", [
    (("--chunk-index", "0", "--ordinal", "0"), "ordinal"),
    (("--chunk-index", "0", "--ordinal", "27"), "ordinal"),
    (("--chunk-index", "-1", "--ordinal", "1"), "chunk_index"),
])
def test_malformed_hint_queries_are_input_errors(world: HintWorld, argv: tuple[str, ...], message: str) -> None:
    start_cs = SPANS[(0, 1)] // 10
    code, result, err = world.pilot.pilot("chunk-hint-candidate", "--recording-id", world.query_recording, *argv,
                                          "--start-cs", str(start_cs), "--end-cs", str(start_cs + SPAN_MS // 10))
    assert code == 2 and result is None and message in err


def test_short_spans_and_bad_recording_ids_are_input_errors(world: HintWorld) -> None:
    assert world.hint(0, 1, end_ms=SPANS[(0, 1)] + 1000)[0] == 2
    code, _, err = world.pilot.pilot("chunk-hint-candidate", "--recording-id", "rec_bad", "--chunk-index", "0",
                                     "--ordinal", "1", "--start-cs", "150", "--end-cs", "550")
    assert code == 2 and "recording_id" in err


@pytest.mark.parametrize("chunk_index, ordinal, start_key, code", [
    (9, 1, (0, 1), "chunk_not_found"),
    (0, 3, (0, 1), "hint_not_found"),
    # The span of c0-s1 cannot be passed off as ordinal 2 of the same chunk ...
    (0, 2, (0, 1), "span_not_in_hint_segment"),
    # ... nor as the equal-looking ordinal 1 of the other chunk.
    (1, 1, (0, 1), "span_not_in_hint_segment"),
    (0, 1, (0, 2), "span_not_in_hint_segment"),
])
def test_a_span_is_accepted_only_under_its_own_chunk_and_ordinal(
    world: HintWorld, chunk_index: int, ordinal: int, start_key: tuple[int, int], code: str,
) -> None:
    exit_code, result, _ = world.hint(chunk_index, ordinal, SPANS[start_key])
    assert exit_code == 1 and result == {"ok": False, "changed": False, "code": code}


def test_a_span_across_the_speaker_turn_is_refused(world: HintWorld) -> None:
    turn = TURNS_MS[0]
    for ordinal in (1, 2):
        assert world.hint(0, ordinal, turn - 2000, turn + 2000)[1]["code"] == "span_not_in_hint_segment"


# --- refusals: backing rows -------------------------------------------------------------------------------------------


def _insert_segment(world: HintWorld, chunk_index: int, start_ms: int, end_ms: int, ordinal: int | None) -> None:
    """Adds one synthetic segment (and optionally a hint) to the query recording, as a conflicting backing row."""
    chunk_id = world.chunk(chunk_index)[0]
    with closing(sqlite3.connect(world.harness.settings.db_path)) as raw:
        cursor = raw.execute("INSERT INTO segments (recording_id, chunk_id, start_ms, end_ms, text, text_norm) "
                             "VALUES (?, ?, ?, ?, ?, ?)", (world.query_recording, chunk_id, start_ms, end_ms,
                                                            SAME_TEXT, SAME_TEXT))
        if ordinal is not None:
            raw.execute("INSERT INTO segment_chunk_speakers (segment_id, recording_id, chunk_id, ordinal, source) "
                        "VALUES (?, ?, ?, ?, 'openai_diarized_json')",
                        (cursor.lastrowid, world.query_recording, chunk_id, ordinal))
        raw.commit()


def test_two_segments_with_the_same_hint_holding_the_span_are_ambiguous(world: HintWorld) -> None:
    _, start_ms, end_ms = _rows(world.harness, "SELECT id, start_ms, end_ms FROM segments WHERE id = ?",
                                world.hinted_segment(0, 1))[0]
    _insert_segment(world, 0, start_ms, end_ms, ordinal=1)
    assert world.hint(0, 1)[1]["code"] == "hint_segment_ambiguous"


def test_an_unattributed_overlapping_segment_refuses(world: HintWorld) -> None:
    # Overlapping speech is stored without a speaker; it must block the span, not be ignored.
    start = SPANS[(0, 1)]
    _insert_segment(world, 0, start + 1000, start + 1500, ordinal=None)
    assert world.hint(0, 1)[1]["code"] == "span_overlapped"


def test_a_hinted_span_outside_the_attested_chunk_is_refused(world: HintWorld) -> None:
    _, _, chunk_end_ms = world.chunk(1)
    _insert_segment(world, 1, chunk_end_ms, chunk_end_ms + 5000, ordinal=3)
    start_ms = -(-chunk_end_ms // 10) * 10 + 100
    assert world.hint(1, 3, start_ms)[1]["code"] == "source_not_canonical"  # never clamped into the chunk


def test_an_erased_hinted_segment_or_transcript_refuses(world: HintWorld) -> None:
    erase_segment(world.harness, world.query_recording, world.hinted_segment(0, 1))
    assert world.hint(0, 1)[1]["code"] == "hint_not_found"  # the hint row went with its segment
    assert world.hint(1, 1)[1]["code"] == "candidate"  # the other chunk is unaffected

    response = confirm_erasure(world.harness, world.query_recording,
                               erasure_token(world.harness, world.query_recording))
    assert response.status_code == 200, response.text
    assert world.hint(1, 1)[1]["code"] == "recording_not_ready"


def test_revoking_one_persons_consent_withdraws_only_their_hint_proposals(world: HintWorld) -> None:
    # Voice X's references are tombstoned; voice Y's stay. The X-voice spans must not fall back to any name, the
    # Y-voice spans are unaffected, and the archive still holds no speaker decision.
    before = world.archive_state()
    code, result, _ = world.pilot.pilot("revoke-consent", "--consent-id", CONSENT_X, "--confirm-consent", CONSENT_X,
                                        "--stop-id", STOP_X)
    assert code == 0 and result["code"] == "consent_revoked", result
    assert world.pilot.pilot("replay")[1]["code"] == "caught_up"
    person_y = world.person_y["person_id"]
    for (chunk_index, ordinal), voice in VOICE_OF.items():
        result = world.hint(chunk_index, ordinal)[1]
        expected = (False, "no_match", None) if voice == X_HZ else (True, "candidate", person_y)
        assert (result["ok"], result["code"], result["candidate_person_id"]) == expected, result
    assert world.archive_state() == before


def test_expired_audio_refuses(world: HintWorld) -> None:
    # The deadline itself already counts as expired.
    _execute(world.harness, "UPDATE recordings SET audio_expires_at_ms = ? WHERE id = ?", to_ms(world.harness.clock()),
             world.query_recording)
    assert world.hint(0, 1)[1]["code"] == "audio_expired"


def _assign_speaker(world: HintWorld, segment_id: int) -> None:
    path = f"/v1/admin/recordings/{world.query_recording}/segments/{segment_id}/speaker"
    response = _admin(world.harness, "PUT", path, json={"label": "A"})
    assert response.status_code == 200, response.text


def _correct_other_segment(world: HintWorld) -> None:
    segment_id = world.hinted_segment(1, 2)
    response = _admin(world.harness, "POST",
                      f"/v1/admin/recordings/{world.query_recording}/segments/{segment_id}/corrections",
                      json={"text": "直しました。"})
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("change", ["assign_speaker", "erase_segment", "correct_other_segment"])
def test_a_backing_row_changed_while_embedding_withholds_the_proposal(world: HintWorld, change: str) -> None:
    segment_id = world.hinted_segment(0, 1)
    world.backend.during = {
        "assign_speaker": lambda: _assign_speaker(world, segment_id),
        "erase_segment": lambda: erase_segment(world.harness, world.query_recording, segment_id),
        "correct_other_segment": lambda: _correct_other_segment(world),
    }[change]
    code, result, _ = world.hint(0, 1)
    assert world.backend.during is None, "the change must have run inside the embedding"
    assert code == 1 and result == {"ok": False, "changed": False, "code": "authorization_changed"}


def test_query_erased_after_reference_matching_withholds_the_proposal(
    world: HintWorld, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentch import voice_reference_pilot as pilot

    propose = pilot.propose_chunk_hint_candidate
    segment_id = world.hinted_segment(0, 1)

    def propose_then_erase(*args: Any, **kwargs: Any) -> Any:
        answer = propose(*args, **kwargs)
        assert answer.code == "candidate"
        erase_segment(world.harness, world.query_recording, segment_id)
        return answer

    monkeypatch.setattr(pilot, "propose_chunk_hint_candidate", propose_then_erase)
    code, result, _ = world.hint(0, 1)
    assert code == 1 and result == {"ok": False, "changed": False, "code": "authorization_changed"}


def test_the_pilot_switches_gate_the_hint_query(world: HintWorld, monkeypatch: pytest.MonkeyPatch) -> None:
    heard = len(world.backend.heard)
    monkeypatch.setenv("AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED", "0")
    code, result, err = world.hint(0, 1)
    assert code == 2 and result is None and "nothing was done" in err
    monkeypatch.setenv("AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED", "1")
    world.pilot.write_config(world.pilot.config(enabled=False))
    assert world.hint(0, 1)[0] == 2
    assert len(world.backend.heard) == heard  # nothing was embedded


# --- matcher entry point ----------------------------------------------------------------------------------------------


class _UntouchableSource:
    def read_authorized(self, request: object, *, max_references: int) -> list[object]:
        raise AssertionError("a disabled or malformed proposal must not read references")

    def confirm_still_authorized(self, request: object, reference_ids: tuple[str, ...]) -> bool:
        raise AssertionError("a disabled or malformed proposal must not read references")


def _hint_query(**overrides: Any) -> ChunkHintQuery:
    fields: dict[str, Any] = {
        "recording_id": "rec_" + "0" * 32, "chunk_index": 1, "ordinal": 1, "segment_id": 7, "extractor": SPEC,
        "span": SpanQuality(speech_ms=SPAN_MS, overlap=False, noisy=False), "vector": list(DIRECTIONS[X_HZ]),
    }
    fields.update(overrides)
    return ChunkHintQuery(**fields)


def test_the_hint_proposal_is_disabled_by_default_and_names_only_its_segment() -> None:
    result = propose_chunk_hint_candidate(_hint_query(), _UntouchableSource())
    assert (result.code, result.hint_key, result.segment_id, result.candidate_person_id) == ("disabled", "c1-s1", 7,
                                                                                           None)


@pytest.mark.parametrize("overrides", [{"ordinal": 0}, {"ordinal": 27}, {"chunk_index": -1}, {"segment_id": 0},
                                       {"ordinal": True}, {"recording_id": "rec_bad"}])
def test_malformed_hint_proposals_raise_before_reading(overrides: dict[str, Any]) -> None:
    with pytest.raises(VoiceMatchInputError):
        propose_chunk_hint_candidate(_hint_query(**overrides), _UntouchableSource(), enabled=True)
