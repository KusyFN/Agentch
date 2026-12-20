"""SYNTHETIC-only tests for consent registration and bounded voice reference enrollment (Issue #66, library only).

Every recording is a synthesized tone written by the real streaming worker with its block commitments on, so every
enrollment derives from writer-attested chunks through a real admin grant. The embedding backend is a test-only
stand-in, the key is ephemeral, and the store and the revocation witness are new files in separate directories under
``tmp_path``. No real voice, recording, person, model, network, route or setting is used. A "restart" closes and
reopens every handle; it is not a killed process, so on-disk durability is not verified here.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import shutil
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

if os.environ.get("AGENTCH_REQUIRE_VOICE_REFERENCES") == "1":
    import cryptography.hazmat.primitives.ciphers.aead  # noqa: F401  (fail, never skip, when required)
else:
    pytest.importorskip("cryptography.hazmat.primitives.ciphers.aead")

from conftest import Harness, synth_samples  # noqa: E402
from test_voice_reference_intents import (  # noqa: E402
    LONG_PARTS,
    _body,
    _create_person,
    _enable,
    _grant,
    _link,
    _revoke,
    _rows,
    _segment,
    _speaker_id,
)
from test_voice_reference_probe import _process_streamed  # noqa: E402

from agentch import voice_reference_revocation_witness as authority  # noqa: E402
from agentch.db import connect  # noqa: E402
from agentch.timeutil import to_ms  # noqa: E402
from agentch.voice_match_preview import ExtractorSpec, SpanQuality  # noqa: E402
from agentch.voice_reference_eligibility import (  # noqa: E402
    PURPOSE_RETAIN_REFERENCE,
    PURPOSE_SUGGEST_FOR_HUMAN_REVIEW,
    ReuseConsent,
    ReuseEligibilityInputError,
)
from agentch.voice_reference_enrollment import EnrollmentResult, enroll_reference  # noqa: E402
from agentch.voice_reference_envelope import ReferenceEnvelopeInputError  # noqa: E402
from agentch.voice_reference_revocation_witness import (  # noqa: E402
    RevocationWitness,
    initialize_revocation_witness,
    open_revocation_witness,
    replay_stops,
)
from agentch.voice_reference_snapshot_source import StoreAuthorizedReferenceSource  # noqa: E402
from agentch.voice_reference_store import (  # noqa: E402
    ConsentRegistration,
    ReferenceStore,
    ReferenceStoreError,
    initialize_reference_store,
    open_reference_store,
)
from agentch.voice_speaker_candidate import DiarizedSlotQuery, SpeakerNameCandidate, propose_speaker_candidate  # noqa: E402

SEEDS = (701, 702, 703)  # first source, second source, unseen third recording
DIM = 8
SPEC = ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="cd" * 32, dimension=DIM)
VOICE_DIRECTION = np.arange(1.0, DIM + 1.0)  # every synthetic tone "sounds like" this one direction
STRANGER = [2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # orthogonal to VOICE_DIRECTION
STORE_ID = "vrs_" + "7" * 32
KEY_ID = "test-key-enroll"
CONSENT = "vrc_" + "e1" * 16
OTHER_CONSENT = "vrc_" + "e2" * 16
NEW_CONSENT = "vrc_" + "e3" * 16
REF_1 = "vrr_" + "f1" * 16
REF_2 = "vrr_" + "f2" * 16
REF_3 = "vrr_" + "f3" * 16
STOP_1 = "vst_" + "d1" * 16
STOP_2 = "vst_" + "d2" * 16
DAY_MS = 24 * 3_600_000
BOTH_PURPOSES = frozenset({PURPOSE_RETAIN_REFERENCE, PURPOSE_SUGGEST_FOR_HUMAN_REVIEW})
SPAN_MS = 4_000


def synthetic_voice_vector(waveform: np.ndarray) -> list[float]:
    """TEST-ONLY: the shared direction plus a small jitter from the samples, so no two spans give equal vectors."""
    digest = hashlib.sha256(np.asarray(waveform, dtype="<f4").tobytes()).digest()
    jitter = (np.frombuffer(digest[:DIM], dtype=np.uint8) / 255.0 - 0.5) * 0.2
    return [float(value) for value in VOICE_DIRECTION + jitter]


class SyntheticVoiceBackend:
    """Stand-in EmbeddingBackend. ``during`` runs inside embed(), while no database transaction is open."""

    def __init__(self, during: Callable[[], None] | None = None, error: Exception | None = None) -> None:
        self.spec = SPEC
        self.during = during
        self.error = error
        self.calls = 0

    def embed(self, waveform: np.ndarray) -> object:
        self.calls += 1
        if self.during is not None:
            self.during()
        if self.error is not None:
            raise self.error
        return synthetic_voice_vector(waveform)


class _StopLookup:
    """A ConsentStopLookup that is not the witness: a wrong store id or an unavailable authority."""

    def __init__(self, store_id: str, error: Exception | None = None) -> None:
        self.store_id = store_id
        self.error = error

    def stop_for_consent(self, consent_id: str) -> object | None:
        if self.error is not None:
            raise self.error
        return None


@dataclasses.dataclass
class World:
    harness: Harness
    tmp_path: Path
    recordings: tuple[str, str, str]
    person: dict[str, Any]
    other_person: dict[str, Any]
    intents: dict[str, str]  # "first" (recording 1, slot A), "second" (recording 2, slot A), "other" (recording 1, B)
    key: bytes = dataclasses.field(repr=False)
    conn: sqlite3.Connection | None = None
    witness: RevocationWitness | None = None
    store: ReferenceStore | None = None
    clock_failure: Exception | None = None

    @property
    def settings(self) -> Any:
        return dataclasses.replace(self.harness.settings, voice_reference_intents_enabled=True)

    @property
    def store_path(self) -> Path:
        return self.tmp_path / "reference-store-domain" / "testonly-voice-reference-store.sqlite3"

    @property
    def witness_dir(self) -> Path:
        return self.tmp_path / "witness-domain"

    def clock_ms(self) -> int:
        """Store and witness clock: the harness clock in ms, so audio deadlines and stamps share one timeline."""
        if self.clock_failure is not None:
            raise self.clock_failure
        return to_ms(self.harness.clock())

    def open_handles(self) -> None:
        self.conn = connect(self.harness.settings.db_path)
        self.witness = open_revocation_witness(self.witness_dir, store_id=STORE_ID, store_path=self.store_path,
                                               clock_ms=self.clock_ms)
        self.store = open_reference_store(self.store_path, store_id=STORE_ID, trusted_source=self.witness,
                                          clock_ms=self.clock_ms)

    def close_handles(self) -> None:
        for handle in (self.store, self.witness, self.conn):
            if handle is not None:
                handle.close()
        self.conn = self.witness = self.store = None

    def restart(self) -> None:
        self.close_handles()
        self.open_handles()

    def consent(self, *, consent_id: str = CONSENT, person: dict[str, Any] | None = None,
                purposes: frozenset[str] = BOTH_PURPOSES, expires_in_ms: int = 20 * DAY_MS) -> ReuseConsent:
        subject = (person or self.person)["person_id"]
        return ReuseConsent(consent_id, subject, purposes, self.clock_ms() + expires_in_ms, None)

    def register(self, consent: ReuseConsent | None = None, *, explicit: object = True) -> ConsentRegistration:
        return self.store.register_consent(consent or self.consent(), stop_lookup=self.witness,
                                           explicit_consent=explicit)

    def enroll(self, intent: str, backend: Any = None, *, reference_id: str = REF_1, consent_id: str = CONSENT,
               settings: Any = None, intent_id: str | None = None) -> EnrollmentResult:
        return enroll_reference(
            self.conn, settings or self.settings, intent_id or self.intents[intent],
            backend if backend is not None else SyntheticVoiceBackend(),
            store=self.store, reference_id=reference_id, consent_id=consent_id, key=self.key, key_id=KEY_ID,
            clock=self.harness.clock,
        )

    def publish_revocation(self, consent_id: str = CONSENT, stop_id: str = STOP_1) -> None:
        self.witness.publish_consent_revocation(stop_id=stop_id, consent_id=consent_id,
                                                expected_head=self.witness.head())

    def replay(self) -> None:
        assert replay_stops(self.witness, self.store).caught_up

    def store_rows(self, sql: str) -> list[tuple]:
        """Inspects the store file directly, bypassing the library."""
        with closing(sqlite3.connect(self.store_path, isolation_level=None)) as raw:
            return raw.execute(sql).fetchall()

    def references(self) -> list[tuple]:
        return self.store_rows("SELECT reference_id, person_id, source_intent_id, source_recording_id"
                               " FROM vrs_references ORDER BY reference_id")

    def query_vector(self, recording_id: str) -> list[float]:
        """The stand-in vector of a 4 s span of slot A in ``recording_id``, computed from the synthesized samples."""
        seed = SEEDS[self.recordings.index(recording_id)]
        _, start_ms, _ = _segment(self.harness, recording_id, "A")
        start_ms = -(-start_ms // 10) * 10 + 100
        samples = synth_samples(LONG_PARTS, seed)[start_ms * 16:(start_ms + SPAN_MS) * 16]
        return synthetic_voice_vector(samples.astype(np.float32) / np.float32(32768.0))

    def propose(self, recording_id: str, vector: list[float]) -> SpeakerNameCandidate:
        slot = DiarizedSlotQuery(recording_id=recording_id, label="A",
                                 speaker_id=_speaker_id(self.harness, recording_id, "A"), extractor=SPEC,
                                 span=SpanQuality(speech_ms=SPAN_MS, overlap=False, noisy=False), vector=vector)
        source = StoreAuthorizedReferenceSource(self.store, key=self.key, key_id=KEY_ID)
        return propose_speaker_candidate(slot, source, enabled=True)


def _private_dir(path: Path) -> None:
    path.mkdir(mode=0o700)
    path.chmod(0o700)


@pytest.fixture
def world(harness: Harness, tmp_path: Path) -> Iterator[World]:
    """Three attested recordings. One synthetic person is linked to slot A of recordings 1 and 2 with one granted
    intent each; another person has an intent on slot B of recording 1. Recording 3 has no link and no intent.
    The witness and the store are new and empty; no consent is registered yet."""
    _enable(harness)
    recordings = tuple(_process_streamed(harness, list(SEEDS), capture=True))
    person = _create_person(harness, "Synthetic Person One")
    other_person = _create_person(harness, "Synthetic Person Two")
    _link(harness, recordings[0], "A", person["person_id"])
    _link(harness, recordings[1], "A", person["person_id"])
    _link(harness, recordings[0], "B", other_person["person_id"])
    intents = {
        "first": _grant(harness, _body(harness, recordings[0], "A", person))["intent_id"],
        "second": _grant(harness, _body(harness, recordings[1], "A", person))["intent_id"],
        "other": _grant(harness, _body(harness, recordings[0], "B", other_person))["intent_id"],
    }
    state = World(harness, tmp_path, recordings, person, other_person, intents, key=os.urandom(32))
    _private_dir(tmp_path / "reference-store-domain")
    _private_dir(state.witness_dir)
    initialize_revocation_witness(state.witness_dir, store_id=STORE_ID, store_path=state.store_path,
                                  clock_ms=state.clock_ms)
    with open_revocation_witness(state.witness_dir, store_id=STORE_ID, store_path=state.store_path,
                                 clock_ms=state.clock_ms) as initial_witness:
        initialize_reference_store(state.store_path, store_id=STORE_ID, trusted_source=initial_witness,
                                   clock_ms=state.clock_ms)
    state.open_handles()
    try:
        yield state
    finally:
        state.close_handles()


def _main_state(harness: Harness) -> dict[str, list[tuple]]:
    tables = ("voice_reference_intents", "transcript_mutations", "people", "recording_speaker_people",
              "recording_speakers", "segments", "audio_files", "chunks")
    return {table: _rows(harness, f"SELECT * FROM {table} ORDER BY rowid") for table in tables}


def _refused(code: str) -> EnrollmentResult:
    return EnrollmentResult(enrolled=False, changed=False, code=code)


ENROLLED = EnrollmentResult(enrolled=True, changed=True, code="enrolled")
ALREADY_ENROLLED = EnrollmentResult(enrolled=True, changed=False, code="already_enrolled")


# --- end to end ----------------------------------------------------------------------------------------------------


def test_two_authorized_recordings_enroll_one_person_and_an_unseen_third_gets_only_a_review_candidate(
    world: World, caplog: pytest.LogCaptureFixture,
) -> None:
    first, second, third = world.recordings
    assert world.register().changed is True
    before = _main_state(world.harness)

    with caplog.at_level(logging.DEBUG):
        assert world.enroll("first", reference_id=REF_1) == ENROLLED
        # One source recording is not enough support: the two-distinct-source gate abstains.
        assert world.propose(third, world.query_vector(third)).code == "no_match"
        assert world.enroll("second", reference_id=REF_2) == ENROLLED

    person_id = world.person["person_id"]
    assert world.references() == [(REF_1, person_id, world.intents["first"], first),
                                  (REF_2, person_id, world.intents["second"], second)]
    assert world.store_rows("SELECT COUNT(*) FROM vrs_envelopes") == [(2,)]

    candidate = world.propose(third, world.query_vector(third))
    assert candidate == SpeakerNameCandidate("candidate", _speaker_id(world.harness, third, "A"), person_id)
    assert candidate.requires_human_confirmation is True and candidate.calibrated is False
    assert world.propose(third, STRANGER).code == "no_match"

    # Enrollment and proposal never touch the main database: no link, name, label or intent changes.
    assert _main_state(world.harness) == before
    assert _rows(world.harness, "SELECT COUNT(*) FROM recording_speaker_people WHERE recording_id = ?", third) == [(0,)]
    secrets = (REF_1, REF_2, person_id, world.intents["first"], first, str(world.store_path))
    assert not any(secret in record.getMessage() for record in caplog.records for secret in secrets)
    assert not any(secret in repr(ENROLLED) for secret in secrets)


# --- consent registration ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("explicit", [False, None, 1, "yes"])
def test_consent_without_an_exact_true_confirmation_is_refused_and_writes_nothing(world: World, explicit: object) -> None:
    assert world.register(explicit=explicit).decision.code == "explicit_consent_missing"
    assert world.store_rows("SELECT COUNT(*) FROM vrs_consents") == [(0,)]


def test_consent_registration_is_new_or_identical_and_never_updates_a_row(world: World) -> None:
    consent = world.consent()
    first = world.register(consent)
    assert first.decision.allowed and first.changed is True
    again = world.register(consent)  # a retry after a lost reply
    assert again.decision.allowed and again.changed is False
    for changed in (dataclasses.replace(consent, expires_at_ms=consent.expires_at_ms + 1),
                    dataclasses.replace(consent, subject_person_id=world.other_person["person_id"]),
                    dataclasses.replace(consent, purposes=frozenset({PURPOSE_RETAIN_REFERENCE}))):
        assert world.register(changed).decision.code == "consent_conflict"
    assert world.store_rows("SELECT consent_id, subject_person_id, expires_at_ms, revoked_at_ms FROM vrs_consents") == [
        (CONSENT, world.person["person_id"], consent.expires_at_ms, None)]


def test_consent_registration_refuses_unpermitted_purposes_and_past_expiry(world: World) -> None:
    relabel = world.consent(purposes=BOTH_PURPOSES | {"automatic_relabel"})
    assert world.register(relabel).decision.code == "purpose_not_permitted"
    assert world.register(world.consent(expires_in_ms=0)).decision.code == "reuse_consent_expired"
    assert world.store_rows("SELECT COUNT(*) FROM vrs_consents") == [(0,)]
    with pytest.raises(ReuseEligibilityInputError):
        world.register(dataclasses.replace(world.consent(), revoked_at_ms=world.clock_ms()))
    with pytest.raises(ReuseEligibilityInputError):
        world.register(dataclasses.replace(world.consent(), consent_id="vrc_short"))


def test_a_consent_the_witness_stopped_is_never_registered_even_if_the_store_never_held_it(world: World) -> None:
    # The stop is published and replayed before the store ever saw the consent: the store only advanced its
    # checkpoint. Registration must still refuse, because it asks the witness inside its write transaction.
    world.publish_revocation(consent_id=OTHER_CONSENT)
    world.replay()
    assert world.register(world.consent(consent_id=OTHER_CONSENT)).decision.code == "reuse_consent_revoked"

    assert world.register().changed is True
    world.publish_revocation(consent_id=CONSENT, stop_id=STOP_2)
    world.replay()
    assert world.register().decision.code == "reuse_consent_revoked"
    assert world.store_rows("SELECT consent_id, revoked_at_ms IS NOT NULL FROM vrs_consents") == [(CONSENT, 1)]


def test_consent_registration_fails_closed_without_a_current_authority(world: World) -> None:
    world.publish_revocation(consent_id=OTHER_CONSENT)  # published, not yet replayed into the store
    assert world.register().decision.code == "store_behind_authority"
    world.replay()
    unavailable = _StopLookup(STORE_ID, error=OSError("witness unreachable"))
    assert world.store.register_consent(world.consent(), stop_lookup=unavailable,
                                        explicit_consent=True).decision.code == "revocation_lookup_unavailable"
    consent = world.consent()  # built before the clock fails
    world.clock_failure = RuntimeError("clock unavailable")
    assert world.register(consent).decision.code == "trusted_stamp_unavailable"
    world.clock_failure = None
    with pytest.raises(ReferenceStoreError):
        world.store.register_consent(world.consent(), stop_lookup=_StopLookup("vrs_" + "8" * 32),
                                     explicit_consent=True)
    assert world.store_rows("SELECT COUNT(*) FROM vrs_consents") == [(0,)]


# --- enrollment refusals before any audio is read -------------------------------------------------------------------


@pytest.mark.parametrize("case", ["none_registered", "other_person", "no_retain_purpose", "other_consent_id"])
def test_wrong_or_missing_consent_refuses_before_any_audio_is_read(world: World, case: str) -> None:
    consent_id = CONSENT
    if case == "other_person":
        assert world.register(world.consent(person=world.other_person)).changed
    elif case == "no_retain_purpose":
        assert world.register(world.consent(purposes=frozenset({PURPOSE_SUGGEST_FOR_HUMAN_REVIEW}))).changed
    elif case == "other_consent_id":
        assert world.register().changed
        consent_id = OTHER_CONSENT
    backend = SyntheticVoiceBackend()
    assert world.enroll("first", backend, consent_id=consent_id) == _refused("reuse_consent_missing")
    assert backend.calls == 0 and world.references() == []


def test_an_intent_derivation_confirmation_is_not_a_retention_consent(world: World) -> None:
    # The grant carried confirm_consent: true. That authorizes derivation only and never stands in for consent B.
    backend = SyntheticVoiceBackend()
    assert world.enroll("first", backend) == _refused("reuse_consent_missing")
    assert backend.calls == 0


def test_expired_consent_or_audio_and_ended_intents_are_refused_before_extraction(world: World) -> None:
    assert world.register(world.consent(expires_in_ms=3_600_000)).changed
    world.harness.clock.advance(hours=2)
    backend = SyntheticVoiceBackend()
    assert world.enroll("first", backend) == _refused("reuse_consent_expired")

    assert world.register(world.consent(consent_id=OTHER_CONSENT)).changed
    assert _revoke(world.harness, world.intents["first"]).status_code == 200
    assert world.enroll("first", backend, consent_id=OTHER_CONSENT) == _refused("intent_not_usable")

    world.harness.clock.advance(days=11)  # past the 10-day audio deadline of every recording
    assert world.enroll("second", backend, consent_id=OTHER_CONSENT) == _refused("intent_not_usable")
    assert world.enroll("x", backend, consent_id=OTHER_CONSENT, intent_id="vri_" + "0" * 32) == _refused(
        "intent_not_found")
    assert backend.calls == 0 and world.references() == []


def test_one_intent_gives_one_reference_and_another_persons_intent_needs_its_own_consent(world: World) -> None:
    assert world.register().changed
    assert world.enroll("first", reference_id=REF_1) == ENROLLED
    backend = SyntheticVoiceBackend()
    assert world.enroll("first", backend, reference_id=REF_2) == _refused("intent_already_used")
    assert backend.calls == 0
    # Another person's intent in the same recording is independent, but needs that person's own consent.
    assert world.enroll("other", backend, reference_id=REF_3) == _refused("reuse_consent_missing")
    assert world.register(world.consent(consent_id=OTHER_CONSENT, person=world.other_person)).changed
    assert world.enroll("other", backend, reference_id=REF_3, consent_id=OTHER_CONSENT) == ENROLLED
    assert [row[0] for row in world.references()] == [REF_1, REF_3]


def test_disabled_feature_and_invalid_backend_read_nothing(world: World) -> None:
    assert world.register().changed
    backend = SyntheticVoiceBackend()
    disabled = dataclasses.replace(world.harness.settings, voice_reference_intents_enabled=False)
    assert world.enroll("first", backend, settings=disabled) == _refused("feature_disabled")
    backend.spec = None
    assert world.enroll("first", backend) == _refused("invalid_backend")
    assert backend.calls == 0 and world.references() == []


def test_a_store_behind_the_witness_refuses_until_replay(world: World) -> None:
    assert world.register().changed
    world.publish_revocation(consent_id=OTHER_CONSENT)  # an unrelated stop, not yet applied
    backend = SyntheticVoiceBackend()
    assert world.enroll("first", backend) == _refused("store_behind_authority")
    assert backend.calls == 0
    world.replay()
    assert world.enroll("first", backend) == ENROLLED and backend.calls == 1


# --- changes while the backend runs ----------------------------------------------------------------------------------


@pytest.mark.parametrize(("replayed", "code"), [(False, "store_behind_authority"), (True, "reuse_consent_revoked")])
def test_consent_revoked_during_extraction_discards_the_vector(world: World, replayed: bool, code: str) -> None:
    assert world.register().changed

    def revoke_consent() -> None:
        world.publish_revocation()
        if replayed:
            world.replay()

    backend = SyntheticVoiceBackend(during=revoke_consent)
    assert world.enroll("first", backend) == _refused(code)
    assert backend.calls == 1
    assert world.references() == [] and world.store_rows("SELECT COUNT(*) FROM vrs_envelopes") == [(0,)]


def test_intent_revoked_during_extraction_discards_the_vector(world: World) -> None:
    assert world.register().changed
    backend = SyntheticVoiceBackend(during=lambda: _revoke(world.harness, world.intents["first"]))
    assert world.enroll("first", backend) == _refused("authorization_changed")
    assert backend.calls == 1 and world.references() == []


def test_backend_failure_stores_nothing(world: World) -> None:
    assert world.register().changed
    backend = SyntheticVoiceBackend(error=RuntimeError("synthetic backend failure"))
    assert world.enroll("first", backend) == _refused("extraction_refused")
    assert world.references() == []


def test_an_unavailable_trusted_clock_refuses_before_extraction(world: World) -> None:
    assert world.register().changed
    world.clock_failure = RuntimeError("clock unavailable")
    backend = SyntheticVoiceBackend()
    assert world.enroll("first", backend) == _refused("trusted_stamp_unavailable")
    assert backend.calls == 0 and world.references() == []


# --- restart, replay and no resurrection ------------------------------------------------------------------------------


@pytest.mark.parametrize("rebuild", [False, True])
def test_restoring_a_store_from_before_enrollment_cannot_reuse_an_intent_after_revocation(world, rebuild):
    assert world.register().changed
    before = world.tmp_path / "before-enrollment.sqlite3"
    shutil.copyfile(world.store_path, before)
    assert world.enroll("first") == ENROLLED
    world.publish_revocation()
    world.replay()
    world.close_handles()
    if rebuild:
        world.store_path.unlink()
        with open_revocation_witness(world.witness_dir, store_id=STORE_ID, store_path=world.store_path,
                                     clock_ms=world.clock_ms) as witness:
            initialize_reference_store(world.store_path, store_id=STORE_ID, trusted_source=witness,
                                       clock_ms=world.clock_ms)
    else:
        shutil.copyfile(before, world.store_path)
    world.open_handles()
    world.replay()
    assert world.register(world.consent(consent_id=NEW_CONSENT)).changed
    backend = SyntheticVoiceBackend()
    assert world.enroll("first", backend, reference_id=REF_3, consent_id=NEW_CONSENT) == _refused(
        "intent_already_used")
    assert world.enroll("second", backend, reference_id=REF_1, consent_id=NEW_CONSENT) == _refused(
        "reference_id_conflict")
    assert world.enroll("first", backend, reference_id=REF_1, consent_id=NEW_CONSENT) == _refused(
        "reference_id_conflict")
    assert backend.calls == 0
    assert world.enroll("second", backend, reference_id=REF_3, consent_id=NEW_CONSENT) == ENROLLED
    assert backend.calls == 1


def test_restored_unfinished_enrollment_must_retry_the_exact_binding(world):
    assert world.register().changed
    before = world.tmp_path / "before-enrollment.sqlite3"
    shutil.copyfile(world.store_path, before)
    assert world.enroll("first") == ENROLLED
    world.close_handles()
    shutil.copyfile(before, world.store_path)
    world.open_handles()
    backend = SyntheticVoiceBackend()
    assert world.enroll("first", backend, reference_id=REF_2) == _refused("intent_already_used")
    assert backend.calls == 0
    assert world.enroll("first", backend) == ENROLLED
    assert world.enroll("first", backend) == ALREADY_ENROLLED
    assert backend.calls == 1


def test_interrupted_store_commit_reserves_only_the_exact_retry(world, monkeypatch):
    assert world.register().changed
    genesis = world.witness.head()

    def fail_store_commit(*args, **kwargs):
        raise sqlite3.OperationalError("synthetic interrupted commit")

    with monkeypatch.context() as patch:
        patch.setattr(world.store, "retain", fail_store_commit)
        with pytest.raises(sqlite3.OperationalError, match="interrupted commit"):
            world.enroll("first")
    world.restart()
    assert world.references() == []
    assert world.witness.head() == genesis == world.store.applied_checkpoint()
    backend = SyntheticVoiceBackend()
    assert world.enroll("first", backend, reference_id=REF_2) == _refused("intent_already_used")
    assert world.enroll("second", backend) == _refused("reference_id_conflict")
    assert backend.calls == 0
    assert world.enroll("first", backend) == ENROLLED
    assert world.enroll("first", backend) == ALREADY_ENROLLED
    assert backend.calls == 1
    assert world.witness.head() == genesis
    path = world.witness_dir / authority.WITNESS_FILENAME
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM wtn_reservations").fetchone() == (1,)
    contents = path.read_bytes()
    identifiers = (world.person["person_id"], world.recordings[0], world.intents["first"], CONSENT, REF_1, KEY_ID)
    assert not any(identifier.encode() in contents for identifier in identifiers)
    assert world.key not in contents


def test_reservation_rejects_competing_stop_and_retry_respects_consent(world, monkeypatch):
    assert world.register().changed
    original = world.witness.reserve_enrollment

    def stop_first(binding, *, expected_head):
        world.publish_revocation()
        return original(binding, expected_head=expected_head)

    with monkeypatch.context() as patch:
        patch.setattr(world.witness, "reserve_enrollment", stop_first)
        with pytest.raises(authority.StaleWitnessHead):
            world.enroll("first")
    assert world.references() == []
    world.replay()
    assert world.enroll("first") == _refused("reuse_consent_revoked")
    assert world.register(world.consent(consent_id=NEW_CONSENT)).changed
    assert world.enroll("first", reference_id=REF_2, consent_id=NEW_CONSENT) == ENROLLED


def test_failed_extraction_never_spends_a_grant_or_changes_witness_format(world):
    assert world.register().changed
    path = world.witness_dir / authority.WITNESS_FILENAME
    original = path.read_bytes()
    assert world.enroll("first", SyntheticVoiceBackend(error=RuntimeError("failed"))) == _refused("extraction_refused")
    assert path.read_bytes() == original
    assert world.enroll("first", reference_id=REF_2) == ENROLLED


def test_damaged_or_incomplete_reservation_log_is_refused_on_reopen(world):
    assert world.register().changed
    assert world.enroll("first") == ENROLLED
    assert world.enroll("second", reference_id=REF_2) == ENROLLED
    path = world.witness_dir / authority.WITNESS_FILENAME
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM wtn_reservations")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE wtn_reservations SET binding_tag = binding_tag")
        trigger = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'wtn_reservations_no_update'").fetchone()[0]
        conn.execute("DROP TRIGGER wtn_reservations_no_update")
        with pytest.raises(authority.WitnessError):
            world.witness.head()
        conn.execute("UPDATE wtn_reservations SET binding_tag = ? WHERE position = 1", ("f" * 64,))
        conn.execute(trigger)
    with pytest.raises(authority.WitnessError):
        open_revocation_witness(world.witness_dir, store_id=STORE_ID, store_path=world.store_path,
                                clock_ms=world.clock_ms)


def test_capacity_applies_only_to_new_reservations_and_does_not_block_revocation(world, monkeypatch):
    monkeypatch.setattr(authority, "MAX_ENROLLMENT_RESERVATIONS", 1)
    assert world.register().changed
    assert world.enroll("first") == ENROLLED
    assert world.enroll("first") == ALREADY_ENROLLED
    with pytest.raises(authority.WitnessError, match="maximum"):
        world.enroll("second", reference_id=REF_2)
    assert world.store_rows("SELECT reference_id FROM vrs_envelopes") == [(REF_1,)]
    world.publish_revocation()
    world.replay()
    assert world.store_rows("SELECT COUNT(*) FROM vrs_envelopes") == [(0,)]


def test_restart_replay_is_idempotent_and_a_stopped_reference_never_returns(world: World) -> None:
    assert world.register().changed
    assert world.enroll("first", reference_id=REF_1) == ENROLLED

    world.restart()  # for example after the reply was lost
    backend = SyntheticVoiceBackend()
    assert world.enroll("first", backend, reference_id=REF_1) == ALREADY_ENROLLED
    assert world.enroll("second", backend, reference_id=REF_1) == _refused("reference_id_conflict")
    assert backend.calls == 0

    # The process stops after the witness published the revocation and before the store applied it.
    world.publish_revocation()
    world.restart()
    assert world.enroll("first", backend, reference_id=REF_1) == _refused("store_behind_authority")
    world.replay()
    assert world.enroll("first", backend, reference_id=REF_1) == _refused("reference_ended")
    assert world.enroll("second", backend, reference_id=REF_2) == _refused("reuse_consent_revoked")
    assert backend.calls == 0
    assert world.store_rows("SELECT reference_id, reason FROM vrs_tombstones") == [(REF_1, "consent_revoked")]
    assert world.store_rows("SELECT COUNT(*) FROM vrs_envelopes") == [(0,)]

    # A new consent does not revive the old intent's reference; only a new grant can give a new reference.
    assert world.register(world.consent(consent_id=NEW_CONSENT)).changed
    assert world.enroll("first", backend, reference_id=REF_3, consent_id=NEW_CONSENT) == _refused(
        "intent_already_used")
    assert backend.calls == 0
    assert _revoke(world.harness, world.intents["first"]).status_code == 200
    new_intent = _grant(world.harness, _body(world.harness, world.recordings[0], "A", world.person))["intent_id"]
    assert new_intent != world.intents["first"]
    assert world.enroll("first", backend, reference_id=REF_3, consent_id=NEW_CONSENT,
                        intent_id=new_intent) == ENROLLED
    assert backend.calls == 1


# --- caller input ---------------------------------------------------------------------------------------------------


def test_malformed_caller_input_raises_before_anything_is_read(world: World) -> None:
    backend = SyntheticVoiceBackend()
    with pytest.raises(ReuseEligibilityInputError):
        world.enroll("first", backend, reference_id="vrr_not-an-id")
    with pytest.raises(ReuseEligibilityInputError):
        world.enroll("first", backend, consent_id="vri_" + "1" * 32)
    with pytest.raises(ReferenceEnvelopeInputError):
        enroll_reference(world.conn, world.settings, world.intents["first"], backend, store=world.store,
                         reference_id=REF_1, consent_id=CONSENT, key=b"short", key_id=KEY_ID,
                         clock=world.harness.clock)
    with pytest.raises(TypeError):
        enroll_reference(world.conn, world.settings, world.intents["first"], backend, store=object(),
                         reference_id=REF_1, consent_id=CONSENT, key=world.key, key_id=KEY_ID,
                         clock=world.harness.clock)
    assert backend.calls == 0



def test_intent_ended_after_extraction_is_rechecked_before_encryption(world, monkeypatch):
    import agentch.voice_reference_enrollment as enrollment

    assert world.register().changed
    encode = enrollment.encode_reference_payload

    def revoke_then_encode(*args, **kwargs):
        _revoke(world.harness, world.intents["first"])
        return encode(*args, **kwargs)

    monkeypatch.setattr(enrollment, "encode_reference_payload", revoke_then_encode)
    backend = SyntheticVoiceBackend()
    assert world.enroll("first", backend) == _refused("intent_not_usable")
    assert backend.calls == 1 and world.references() == []
