"""SYNTHETIC-only tests for the one-transaction match snapshot and its candidate source.

Covers ``ReferenceStore.read_match_snapshot`` / ``confirm_match_snapshot`` (agentch/voice_reference_store.py) and
``StoreAuthorizedReferenceSource`` (agentch/voice_reference_snapshot_source.py) feeding the existing
``propose_speaker_candidate``. Every store is a new SQLite file under ``tmp_path``. Vectors are hand-made
8-dimensional values encoded with the versioned payload codec; keys are ephemeral random bytes that are never
written anywhere. ``FakeTrustedSource`` and ``FakeClock`` are in-memory fakes kept outside the SQLite file, so copying
or restoring the file cannot change them. Consent rows and applied stops are written with raw SQL as controlled
fixtures, as in tests/test_voice_reference_store.py, because the library does not provision consents or apply stops.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

if os.environ.get("AGENTCH_REQUIRE_VOICE_REFERENCES") == "1":
    import cryptography.hazmat.primitives.ciphers.aead  # noqa: F401  (fail, never skip, when required)
else:
    pytest.importorskip("cryptography.hazmat.primitives.ciphers.aead")

from agentch import voice_reference_store as store_module  # noqa: E402
from agentch.voice_match_preview import ExtractorSpec, SpanQuality  # noqa: E402
from agentch.voice_reference_eligibility import (  # noqa: E402
    PURPOSE_RETAIN_REFERENCE,
    PURPOSE_SUGGEST_FOR_HUMAN_REVIEW,
    LedgerCheckpoint,
    MatchRequest,
    ReferenceBinding,
    ReuseEligibilityInputError,
)
from agentch.voice_reference_envelope import seal_reference_payload  # noqa: E402
from agentch.voice_reference_payload import encode_reference_payload  # noqa: E402
from agentch.voice_reference_snapshot_source import (  # noqa: E402
    ReferenceSnapshotUnavailable,
    StoreAuthorizedReferenceSource,
)
from agentch.voice_reference_store import (  # noqa: E402
    ENVELOPE_TABLE,
    MAX_TRUSTED_STAMP_AGE_MS,
    MatchSnapshot,
    ReferenceStore,
    TrustedCheckpointStamp,
    initialize_reference_store,
    open_reference_store,
)
from agentch.voice_speaker_candidate import (  # noqa: E402
    MAX_REFERENCES_PER_SNAPSHOT,
    DiarizedSlotQuery,
    SpeakerNameCandidate,
    propose_speaker_candidate,
)

NOW_MS = 1_700_000_000_000
HOUR_MS = 3_600_000
STORE_ID = "vrs_" + "8" * 32
KEY_ID = "test-key-a"
EXTRACTOR = ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="ab" * 16, dimension=8)
OTHER_EXTRACTOR = replace(EXTRACTOR, fingerprint="cd" * 16)  # a newer extractor version of the same namespace
CLEAN = SpanQuality(speech_ms=6_000, overlap=False, noisy=False)
PERSON_P, PERSON_Q, PERSON_R = "per_" + "1" * 32, "per_" + "2" * 32, "per_" + "3" * 32
CONSENT_P, CONSENT_Q, CONSENT_R = "vrc_" + "1" * 32, "vrc_" + "2" * 32, "vrc_" + "3" * 32
REC_P1, REC_P2, REC_P3 = "rec_" + "a1" * 16, "rec_" + "a2" * 16, "rec_" + "a3" * 16
REC_Q1, REC_Q2 = "rec_" + "b1" * 16, "rec_" + "b2" * 16
REC_CURRENT = "rec_" + "cc" * 16
SLOT_SPEAKER_ID = "spk_" + "ee" * 16
SUGGEST = MatchRequest(PURPOSE_SUGGEST_FOR_HUMAN_REVIEW, REC_CURRENT, EXTRACTOR)
CONSENT_EXPIRES_MS = NOW_MS + 24 * HOUR_MS

# Synthetic directions. P lies on axis 0 and Q on axis 1; LOOKALIKE_Q lies about 18 degrees from P.
P_VOICE_1 = [1.0, 0.05, 0, 0, 0, 0, 0, 0]
P_VOICE_2 = [1.0, 0, 0.05, 0, 0, 0, 0, 0]
P_VOICE_3 = [1.0, 0, 0, 0, 0, 0.05, 0, 0]
Q_VOICE_1 = [0, 1.0, 0, 0.05, 0, 0, 0, 0]
Q_VOICE_2 = [0, 1.0, 0, 0, 0.05, 0, 0, 0]
LOOKALIKE_Q_1 = [0.95, 0.3, 0, 0.02, 0, 0, 0, 0]
LOOKALIKE_Q_2 = [0.95, 0.3, 0, 0, 0.02, 0, 0, 0]
CURRENT_SLOT_LIKE_P = [1.0, 0.02, 0.02, 0, 0, 0, 0, 0.01]


def _checkpoint(sequence: int) -> LedgerCheckpoint:
    return LedgerCheckpoint(sequence=sequence, digest=f"{sequence:064x}")  # fixed-shape label, not a hash


class FakeClock:
    def __init__(self) -> None:
        self.now_ms = NOW_MS

    def __call__(self) -> int:
        return self.now_ms


class FakeTrustedSource:
    """TEST FAKE for the external authority. Not a ledger; it only returns scripted stamps."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.latest = _checkpoint(0)
        self.failure: Exception | None = None
        self.reads = 0
        self.before_read: Callable[[int], None] = lambda _read_number: None

    def publish_stop(self) -> None:
        self.latest = _checkpoint(self.latest.sequence + 1)

    def read_stamp(self, store_id: str) -> TrustedCheckpointStamp:
        self.reads += 1
        self.before_read(self.reads)
        if self.failure is not None:
            raise self.failure
        return TrustedCheckpointStamp(store_id, self.latest, self.clock.now_ms)


def _raw(path: Path, sql: str, params: tuple = ()) -> list[tuple]:
    """Controlled fixture access that BYPASSES the library, to provision consents, apply stops or inspect rows."""
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        return conn.execute(sql, params).fetchall()


def _reference_id(recording_id: str, person_id: str, extractor: ExtractorSpec = EXTRACTOR) -> str:
    version = "0" if extractor == EXTRACTOR else "f"
    return "vrr_" + recording_id[4:12] + person_id[4:12] + version * 16


def _binding(person_id: str, consent_id: str, recording_id: str, extractor: ExtractorSpec = EXTRACTOR):
    reference_id = _reference_id(recording_id, person_id, extractor)
    return ReferenceBinding(reference_id, person_id, consent_id, "vri_" + reference_id[4:], recording_id, extractor,
                            NOW_MS + 240 * HOUR_MS)


class Staging:
    """One store file with three people's consents, plus the helpers the scenarios need."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.clock = FakeClock()
        self.authority = FakeTrustedSource(self.clock)
        self.path = tmp_path / "testonly-voice-reference-store.sqlite3"
        self.key = os.urandom(32)  # ephemeral TEST-ONLY key, never persisted
        initialize_reference_store(self.path, store_id=STORE_ID, trusted_source=self.authority, clock_ms=self.clock)
        purposes = f"{PURPOSE_RETAIN_REFERENCE},{PURPOSE_SUGGEST_FOR_HUMAN_REVIEW}"
        for consent_id, person_id in ((CONSENT_P, PERSON_P), (CONSENT_Q, PERSON_Q), (CONSENT_R, PERSON_R)):
            _raw(self.path, "INSERT INTO vrs_consents VALUES (?, ?, ?, ?, NULL)",
                 (consent_id, person_id, purposes, CONSENT_EXPIRES_MS))
        self.store = self.open()

    def open(self, path: Path | None = None) -> ReferenceStore:
        return open_reference_store(path or self.path, store_id=STORE_ID, trusted_source=self.authority,
                                    clock_ms=self.clock)

    def retain(self, person_id: str, consent_id: str, recording_id: str, vector: list[float], *,
               extractor: ExtractorSpec = EXTRACTOR, payload: bytes | None = None) -> str:
        binding = _binding(person_id, consent_id, recording_id, extractor)
        if payload is None:
            payload = encode_reference_payload(vector, extractor=extractor, span=CLEAN)
        assert self.store.retain(binding, payload, key=self.key, key_id=KEY_ID).allowed
        return binding.reference_id

    def retain_two_people(self, q_voices: tuple[list[float], list[float]] = (Q_VOICE_1, Q_VOICE_2)) -> None:
        self.retain(PERSON_P, CONSENT_P, REC_P1, P_VOICE_1)
        self.retain(PERSON_P, CONSENT_P, REC_P2, P_VOICE_2)
        self.retain(PERSON_Q, CONSENT_Q, REC_Q1, q_voices[0])
        self.retain(PERSON_Q, CONSENT_Q, REC_Q2, q_voices[1])

    def apply_stop(self, sql: str, params: tuple = ()) -> None:
        """A stop applied to the live file and published by the authority together (controlled fixture)."""
        self.authority.publish_stop()
        _raw(self.path, sql, params)
        _raw(self.path, "UPDATE vrs_applied_checkpoint SET sequence = ?, digest = ?",
             (self.authority.latest.sequence, self.authority.latest.digest))

    def snapshot(self, request: MatchRequest = SUGGEST, **changes) -> MatchSnapshot:
        options = {"key": self.key, "key_id": KEY_ID, "max_references": MAX_REFERENCES_PER_SNAPSHOT} | changes
        return self.store.read_match_snapshot(request, **options)

    def source(self) -> StoreAuthorizedReferenceSource:
        return StoreAuthorizedReferenceSource(self.store, key=self.key, key_id=KEY_ID)

    def propose(self, source: StoreAuthorizedReferenceSource | None = None, **slot_changes) -> SpeakerNameCandidate:
        return propose_speaker_candidate(current_slot(**slot_changes), source or self.source(), enabled=True)


def current_slot(vector: list[float] = CURRENT_SLOT_LIKE_P, **changes: object) -> DiarizedSlotQuery:
    slot = DiarizedSlotQuery(recording_id=REC_CURRENT, label="B", speaker_id=SLOT_SPEAKER_ID, extractor=EXTRACTOR,
                             span=CLEAN, vector=vector)
    return replace(slot, **changes)


@pytest.fixture
def staging(tmp_path: Path):
    harness = Staging(tmp_path)
    yield harness
    harness.store.close()


@pytest.fixture
def decrypts(monkeypatch) -> list[str]:
    """Records the reference id of every decrypt attempt the store makes."""
    calls: list[str] = []
    original = store_module.open_reference_payload

    def counting(envelope, binding, *, key, key_id):
        calls.append(binding.reference_id)
        return original(envelope, binding, key=key, key_id=key_id)

    monkeypatch.setattr(store_module, "open_reference_payload", counting)
    return calls


def _refused(snapshot: MatchSnapshot, code: str) -> None:
    assert (snapshot.decision.allowed, snapshot.decision.code) == (False, code)
    assert (snapshot.references, snapshot.request, snapshot.applied_checkpoint) == ((), None, None)


def _no_name(result: SpeakerNameCandidate, code: str) -> None:
    assert (result.code, result.candidate_person_id) == (code, None)


# --- the snapshot read ------------------------------------------------------------------------------------------

def test_snapshot_returns_every_eligible_reference_with_its_stored_binding_and_payload(staging):
    staging.retain_two_people()

    snapshot = staging.snapshot()

    assert snapshot.decision.allowed
    assert snapshot.request == SUGGEST and snapshot.key_id == KEY_ID
    assert snapshot.applied_checkpoint == _checkpoint(0)
    assert snapshot.reference_ids == tuple(sorted(snapshot.reference_ids))
    assert {(item.binding.person_id, item.binding.source_recording_id) for item in snapshot.references} == {
        (PERSON_P, REC_P1), (PERSON_P, REC_P2), (PERSON_Q, REC_Q1), (PERSON_Q, REC_Q2)}
    by_recording = {item.binding.source_recording_id: item.payload for item in snapshot.references}
    assert by_recording[REC_Q2] == encode_reference_payload(Q_VOICE_2, extractor=EXTRACTOR, span=CLEAN)
    assert [digest[0] for digest in snapshot.envelope_digests] == list(snapshot.reference_ids)
    assert "payload=" not in repr(snapshot.references[0])  # opened bytes never appear in a repr


def test_snapshot_leaves_out_references_the_policy_refuses_and_keeps_the_rest(staging):
    staging.retain_two_people()
    staging.retain(PERSON_P, CONSENT_P, REC_P3, P_VOICE_3, extractor=OTHER_EXTRACTOR)  # other extractor version
    staging.retain(PERSON_Q, CONSENT_Q, REC_CURRENT, Q_VOICE_1)                       # the query's own recording
    revoked = staging.retain(PERSON_R, CONSENT_R, REC_Q1, Q_VOICE_2)
    staging.apply_stop("UPDATE vrs_consents SET revoked_at_ms = ? WHERE consent_id = ?", (NOW_MS, CONSENT_R))
    ended = _reference_id(REC_P2, PERSON_P)
    staging.apply_stop("INSERT INTO vrs_tombstones VALUES (?, 'erased', ?)", (ended, NOW_MS))

    snapshot = staging.snapshot()

    assert snapshot.decision.allowed
    assert {item.binding.source_recording_id for item in snapshot.references} == {REC_P1, REC_Q1, REC_Q2}
    assert revoked not in snapshot.reference_ids and ended not in snapshot.reference_ids
    assert {item.binding.person_id for item in snapshot.references} == {PERSON_P, PERSON_Q}


def test_snapshot_reads_metadata_and_envelopes_in_one_transaction_between_two_stamps(staging):
    staging.retain_two_people()
    statements: list[str] = []
    staging.store._conn.set_trace_callback(statements.append)
    reads_before = staging.authority.reads

    assert staging.snapshot().decision.allowed

    staging.store._conn.set_trace_callback(None)
    transaction_statements = [s for s in statements if s.split()[0] in {"BEGIN", "COMMIT", "ROLLBACK"}]
    assert transaction_statements == ["BEGIN DEFERRED", "COMMIT"]
    assert staging.authority.reads - reads_before == 2


def test_concurrent_writer_cannot_commit_into_a_snapshot_being_read_rollback_journal(staging):
    staging.retain_two_people()
    reads_before = staging.authority.reads
    writer_blocked: list[bool] = []

    def tombstone_between_stamps(read_number: int) -> None:
        if read_number != reads_before + 2:
            return
        with closing(sqlite3.connect(staging.path, isolation_level=None, timeout=0)) as writer:
            try:
                writer.execute("INSERT INTO vrs_tombstones VALUES (?, 'erased', ?)",
                               (_reference_id(REC_Q1, PERSON_Q), NOW_MS))
                writer_blocked.append(False)
            except sqlite3.OperationalError:
                writer_blocked.append(True)

    staging.authority.before_read = tombstone_between_stamps

    snapshot = staging.snapshot()

    assert writer_blocked == [True]  # the reader's shared lock keeps the writer out until COMMIT
    assert snapshot.decision.allowed and len(snapshot.references) == 4


def test_concurrent_rival_in_wal_mode_is_not_seen_by_the_snapshot_and_fails_the_recheck(staging):
    staging.store.close()
    _raw(staging.path, "PRAGMA journal_mode=WAL")
    staging.store = staging.open()
    staging.retain_two_people()
    writer = staging.open()
    reads_before = staging.authority.reads
    rival_written: list[str] = []

    def retain_rival_between_stamps(read_number: int) -> None:
        if read_number == reads_before + 2 and not rival_written:
            binding = _binding(PERSON_R, CONSENT_R, REC_Q1)
            payload = encode_reference_payload(CURRENT_SLOT_LIKE_P, extractor=EXTRACTOR, span=CLEAN)
            rival_written.append(binding.reference_id)
            assert writer.retain(binding, payload, key=staging.key, key_id=KEY_ID).allowed  # committed meanwhile

    staging.authority.before_read = retain_rival_between_stamps
    try:
        snapshot = staging.snapshot()
    finally:
        writer.close()
    staging.authority.before_read = lambda _n: None

    assert rival_written and snapshot.decision.allowed
    assert rival_written[0] not in snapshot.reference_ids  # one database state: before the rival
    assert staging.store.confirm_match_snapshot(snapshot).code == "snapshot_changed"


def test_more_eligible_references_than_the_bound_refuses_before_any_decryption(staging, decrypts):
    staging.retain_two_people()

    _refused(staging.snapshot(max_references=3), "snapshot_over_bound")
    assert decrypts == []


def test_unavailable_authority_refuses_the_whole_snapshot_before_decryption(staging, decrypts):
    staging.retain_two_people()
    staging.authority.failure = RuntimeError("authority down")

    _refused(staging.snapshot(), "trusted_stamp_unavailable")
    assert decrypts == []


def test_stop_published_but_not_applied_refuses_the_whole_snapshot_before_decryption(staging, decrypts):
    staging.retain_two_people()
    staging.authority.publish_stop()

    _refused(staging.snapshot(), "store_behind_authority")
    assert decrypts == []


def test_stale_stamp_refuses_the_whole_snapshot(staging, decrypts, monkeypatch):
    staging.retain_two_people()
    monkeypatch.setattr(staging.authority, "read_stamp", lambda store_id: TrustedCheckpointStamp(
        store_id, staging.authority.latest, staging.clock.now_ms - MAX_TRUSTED_STAMP_AGE_MS - 1))

    _refused(staging.snapshot(), "trusted_stamp_stale")
    assert decrypts == []


def test_restored_older_copy_is_refused_by_an_independently_newer_authority(staging, decrypts):
    staging.retain_two_people()
    backup = staging.tmp_path / "testonly-backup.sqlite3"
    shutil.copyfile(staging.path, backup)
    staging.apply_stop("UPDATE vrs_consents SET revoked_at_ms = ? WHERE consent_id = ?", (NOW_MS, CONSENT_Q))

    with staging.open(backup) as restored:
        snapshot = restored.read_match_snapshot(SUGGEST, key=staging.key, key_id=KEY_ID, max_references=500)

    _refused(snapshot, "store_behind_authority")
    assert decrypts == []


def test_stop_published_while_reading_withholds_every_opened_payload(staging):
    staging.retain_two_people()
    reads_before = staging.authority.reads
    staging.authority.before_read = (
        lambda n: staging.authority.publish_stop() if n == reads_before + 2 else None)

    _refused(staging.snapshot(), "store_behind_authority")


def test_consent_expiring_between_the_two_stamps_withholds_the_snapshot(staging):
    staging.retain_two_people()
    staging.clock.now_ms = CONSENT_EXPIRES_MS - 1
    reads_before = staging.authority.reads
    staging.authority.before_read = (
        lambda n: setattr(staging.clock, "now_ms", CONSENT_EXPIRES_MS) if n == reads_before + 2 else None)

    _refused(staging.snapshot(), "snapshot_changed")


def test_wrong_key_or_another_stored_key_id_refuses_the_whole_snapshot(staging):
    staging.retain_two_people()

    _refused(staging.snapshot(key=os.urandom(32)), "envelope_rejected")
    _refused(staging.snapshot(key_id="test-key-b"), "envelope_rejected")


def test_malformed_stored_binding_refuses_the_whole_snapshot(staging):
    staging.retain_two_people()
    _raw(staging.path, "UPDATE vrs_references SET person_id = 'not-a-person' WHERE source_recording_id = ?",
         (REC_Q1,))

    _refused(staging.snapshot(), "stored_metadata_invalid")


def test_snapshot_refuses_any_purpose_but_suggest_for_human_review(staging, decrypts):
    staging.retain_two_people()

    _refused(staging.snapshot(replace(SUGGEST, purpose="auto_relabel")), "purpose_not_permitted")
    assert decrypts == []


@pytest.mark.parametrize("bound", [0, MAX_REFERENCES_PER_SNAPSHOT + 1, True, 2.0])
def test_snapshot_bound_must_be_a_positive_integer_within_the_store_total(staging, bound):
    with pytest.raises(ReuseEligibilityInputError, match="max_references"):
        staging.snapshot(max_references=bound)


# --- the recheck ------------------------------------------------------------------------------------------------

def test_recheck_allows_an_unchanged_snapshot_without_decrypting(staging, decrypts):
    staging.retain_two_people()
    snapshot = staging.snapshot()
    decrypts.clear()

    assert staging.store.confirm_match_snapshot(snapshot).allowed
    assert decrypts == []


@pytest.mark.parametrize("change", ["rival", "revocation", "tombstone", "resealed", "restore"])
def test_recheck_refuses_after_any_change_to_the_eligible_set(staging, change):
    staging.retain_two_people()
    backup = staging.tmp_path / "testonly-backup.sqlite3"
    shutil.copyfile(staging.path, backup)
    # A stop that does not touch the eligible set (a tombstone for an id never retained), so the backup is one
    # checkpoint behind the live file.
    staging.apply_stop("INSERT INTO vrs_tombstones VALUES (?, 'erased', ?)", ("vrr_" + "9" * 32, NOW_MS))
    snapshot = staging.snapshot()

    if change == "rival":
        staging.retain(PERSON_R, CONSENT_R, REC_Q1, CURRENT_SLOT_LIKE_P)
        expected = "snapshot_changed"
    elif change == "revocation":
        staging.apply_stop("UPDATE vrs_consents SET revoked_at_ms = ? WHERE consent_id = ?", (NOW_MS, CONSENT_Q))
        expected = "snapshot_changed"
    elif change == "tombstone":
        staging.apply_stop("INSERT INTO vrs_tombstones VALUES (?, 'unlinked', ?)",
                           (_reference_id(REC_Q2, PERSON_Q), NOW_MS))
        expected = "snapshot_changed"
    elif change == "resealed":
        # Same binding and payload, new envelope: the stored bytes are no longer the ones that were opened.
        binding = _binding(PERSON_Q, CONSENT_Q, REC_Q1)
        envelope = seal_reference_payload(encode_reference_payload(Q_VOICE_1, extractor=EXTRACTOR, span=CLEAN),
                                          binding, key=staging.key, key_id=KEY_ID)
        _raw(staging.path, f"UPDATE {ENVELOPE_TABLE} SET envelope = ? WHERE reference_id = ?",
             (envelope, binding.reference_id))
        expected = "snapshot_changed"
    else:
        # The live file is replaced by an older copy; the independent authority is still ahead of it.
        shutil.copyfile(backup, staging.path)
        expected = "store_behind_authority"

    decision = staging.store.confirm_match_snapshot(snapshot)
    assert (decision.allowed, decision.code) == (False, expected)


def test_recheck_refuses_a_checkpoint_advance_even_if_the_set_is_unchanged(staging):
    staging.retain_two_people()
    snapshot = staging.snapshot()
    staging.apply_stop("INSERT INTO vrs_tombstones VALUES (?, 'erased', ?)", ("vrr_" + "9" * 32, NOW_MS))

    assert staging.store.confirm_match_snapshot(snapshot).code == "snapshot_changed"


def test_recheck_of_a_refused_snapshot_is_a_caller_error(staging):
    staging.retain_two_people()
    refused = staging.snapshot(max_references=1)

    with pytest.raises(ReuseEligibilityInputError):
        staging.store.confirm_match_snapshot(refused)


# --- end to end: register once, propose in a later recording, review only what is ambiguous ---------------------

def test_two_confirmed_references_from_other_recordings_propose_that_person_for_review(staging):
    staging.retain_two_people()

    result = staging.propose()

    assert result == SpeakerNameCandidate("candidate", SLOT_SPEAKER_ID, PERSON_P)
    assert result.requires_human_confirmation is True and result.calibrated is False


def test_person_comes_from_the_stored_binding_and_span_from_the_sealed_payload(staging):
    staging.retain_two_people()
    source = staging.source()

    references = source.read_authorized(SUGGEST, max_references=MAX_REFERENCES_PER_SNAPSHOT)

    assert {(ref.binding.person_id, ref.span) for ref in references} == {(PERSON_P, CLEAN), (PERSON_Q, CLEAN)}
    q2 = next(ref for ref in references if ref.binding.source_recording_id == REC_Q2)
    np.testing.assert_array_equal(q2.vector, np.asarray(Q_VOICE_2, dtype="<f4"))
    assert source.confirm_still_authorized(SUGGEST, tuple(sorted(ref.binding.reference_id for ref in references)))


def test_lookalike_rival_yields_no_name(staging):
    staging.retain_two_people(q_voices=(LOOKALIKE_Q_1, LOOKALIKE_Q_2))

    _no_name(staging.propose(), "no_match")


def test_single_supporting_recording_yields_no_name(staging):
    staging.retain(PERSON_P, CONSENT_P, REC_P1, P_VOICE_1)
    staging.retain(PERSON_Q, CONSENT_Q, REC_Q1, Q_VOICE_1)

    _no_name(staging.propose(), "no_match")


def test_references_of_the_current_recording_or_another_extractor_never_support_a_name(staging):
    staging.retain(PERSON_P, CONSENT_P, REC_P1, P_VOICE_1)
    staging.retain(PERSON_P, CONSENT_P, REC_CURRENT, P_VOICE_2)                         # own recording
    staging.retain(PERSON_P, CONSENT_P, REC_P2, P_VOICE_2, extractor=OTHER_EXTRACTOR)  # other extractor

    _no_name(staging.propose(), "no_match")  # only one eligible recording supports P


def test_rival_retained_between_read_and_recheck_withholds_the_candidate(staging, monkeypatch):
    staging.retain_two_people()
    original = staging.store.confirm_match_snapshot

    def retain_rival_then_confirm(snapshot):
        staging.retain(PERSON_R, CONSENT_R, REC_Q1, CURRENT_SLOT_LIKE_P)
        return original(snapshot)

    monkeypatch.setattr(staging.store, "confirm_match_snapshot", retain_rival_then_confirm)

    _no_name(staging.propose(), "authorization_not_confirmed")


def test_revocation_between_read_and_recheck_withholds_the_candidate(staging, monkeypatch):
    staging.retain_two_people()
    original = staging.store.confirm_match_snapshot

    def revoke_then_confirm(snapshot):
        staging.apply_stop("UPDATE vrs_consents SET revoked_at_ms = ? WHERE consent_id = ?", (NOW_MS, CONSENT_P))
        return original(snapshot)

    monkeypatch.setattr(staging.store, "confirm_match_snapshot", revoke_then_confirm)

    _no_name(staging.propose(), "authorization_not_confirmed")


def test_restored_store_yields_no_name(staging):
    staging.retain_two_people()
    backup = staging.tmp_path / "testonly-backup.sqlite3"
    shutil.copyfile(staging.path, backup)
    staging.apply_stop("UPDATE vrs_consents SET revoked_at_ms = ? WHERE consent_id = ?", (NOW_MS, CONSENT_P))

    with staging.open(backup) as restored:
        source = StoreAuthorizedReferenceSource(restored, key=staging.key, key_id=KEY_ID)
        _no_name(staging.propose(source), "references_unavailable")


def test_rival_with_an_authenticated_noisy_span_refuses_instead_of_being_dropped(staging):
    staging.retain(PERSON_P, CONSENT_P, REC_P1, P_VOICE_1)
    staging.retain(PERSON_P, CONSENT_P, REC_P2, P_VOICE_2)
    # A hand-built payload (the encoder refuses noisy spans) for a rival who sounds like the slot.
    noisy_rival = (b"AGVP\x01" + (8).to_bytes(2, "big") + (6_000).to_bytes(4, "big") + b"\x02"
                   + np.asarray(CURRENT_SLOT_LIKE_P, dtype="<f4").tobytes())
    staging.retain(PERSON_Q, CONSENT_Q, REC_Q1, [], payload=noisy_rival)

    _no_name(staging.propose(), "references_unusable")


def test_payload_that_is_not_the_versioned_format_makes_references_unavailable(staging):
    staging.retain_two_people()
    staging.retain(PERSON_R, CONSENT_R, REC_P3, [], payload=b"TEST-ONLY-OPAQUE-DUMMY-PAYLOAD-1")

    _no_name(staging.propose(), "references_unavailable")


def test_over_bound_store_makes_references_unavailable_rather_than_truncating(staging):
    staging.retain_two_people()
    source = staging.source()

    with pytest.raises(ReferenceSnapshotUnavailable) as caught:
        source.read_authorized(SUGGEST, max_references=3)
    assert caught.value.code == "snapshot_over_bound"


def test_disabled_flow_never_reads_the_store(staging):
    staging.retain_two_people()
    reads_before = staging.authority.reads

    result = propose_speaker_candidate(current_slot(), staging.source())

    _no_name(result, "disabled")
    assert staging.authority.reads == reads_before


def test_source_serves_one_query_only(staging):
    staging.retain_two_people()
    source = staging.source()

    assert staging.propose(source).code == "candidate"
    _no_name(staging.propose(source), "references_unavailable")


def test_source_confirms_only_the_exact_request_and_id_list_it_read(staging):
    staging.retain_two_people()
    source = staging.source()
    assert not source.confirm_still_authorized(SUGGEST, ())  # nothing read yet
    ids = tuple(ref.binding.reference_id for ref in source.read_authorized(SUGGEST, max_references=500))

    assert not source.confirm_still_authorized(replace(SUGGEST, query_recording_id=REC_P3), ids)
    assert not source.confirm_still_authorized(SUGGEST, ids[:-1])
    assert not source.confirm_still_authorized(SUGGEST, tuple(reversed(ids)))
    assert source.confirm_still_authorized(SUGGEST, ids)
    assert not source.confirm_still_authorized(SUGGEST, ids)


def test_source_rejects_malformed_construction(staging):
    with pytest.raises(TypeError):
        StoreAuthorizedReferenceSource(object(), key=staging.key, key_id=KEY_ID)
    with pytest.raises(ValueError):
        StoreAuthorizedReferenceSource(staging.store, key=b"short", key_id=KEY_ID)
