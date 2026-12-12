"""TEST-ONLY persistence lifecycle testbed for retained voice references (Issue #66). NOT A PRODUCTION STORE.

Everything in this file exists only to exercise docs/voice-reference-reuse-policy.md against a real SQLite
transaction. No production module imports it, and it must not be copied into agentch/. It is not supported.

* The databases are temporary SQLite files that each test creates under ``tmp_path``. No existing database,
  service, network, audio, vector, key or real identity is used.
* The "payload" is a fixed run of ASCII bytes. It is NOT ciphertext and NOT a vector. The column name
  ``fake_sealed_payload`` only marks where a sealed envelope would go; nothing here seals, encrypts or
  authenticates anything.
* ``SyntheticExternalWitness`` is an in-memory counter that stands in for a revocation authority kept outside the
  database and its backups. It is NOT a ledger: it is not durable, not verified and not tamper-evident, and it
  does not hold the content of a stop event.
* The decision itself comes from the existing pure policy (agentch/voice_reference_eligibility.py). This file
  only loads its inputs from one SQLite read snapshot and enforces "decide first, load the payload second".
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

from agentch.voice_match_preview import ExtractorSpec
from agentch.voice_reference_eligibility import (
    ALLOWED,
    PURPOSE_RETAIN_REFERENCE,
    PURPOSE_SUGGEST_FOR_HUMAN_REVIEW,
    EligibilityDecision,
    EndedReason,
    LedgerCheckpoint,
    LedgerFreshnessEvidence,
    MatchRequest,
    ReferenceBinding,
    ReferenceTombstone,
    ReuseConsent,
    check_match,
    check_retain,
)

NOW_MS = 1_700_000_000_000
HOUR_MS = 3_600_000
EXTRACTOR = ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="ab" * 16, dimension=8)
PERSON = "per_" + "1" * 32
CONSENT = "vrc_" + "1" * 32
OTHER_CONSENT = "vrc_" + "2" * 32
REC_1 = "rec_" + "a1" * 16
REC_2 = "rec_" + "a2" * 16
REC_QUERY = "rec_" + "cc" * 16
REF_1 = "vrr_" + "1" * 32
REF_2 = "vrr_" + "2" * 32
SUGGEST = MatchRequest(PURPOSE_SUGGEST_FOR_HUMAN_REVIEW, REC_QUERY, EXTRACTOR)
# Fixed opaque bytes. Not ciphertext, not a vector, not derived from anything.
DUMMY_PAYLOAD_1 = b"TEST-ONLY-OPAQUE-DUMMY-PAYLOAD-1"
DUMMY_PAYLOAD_2 = b"TEST-ONLY-OPAQUE-DUMMY-PAYLOAD-2"

PAYLOAD_TABLE = "testonly_fake_sealed_payloads"
_SCHEMA = f"""
CREATE TABLE testonly_marker (note TEXT NOT NULL);
INSERT INTO testonly_marker VALUES ('TEST-ONLY synthetic testbed; not a production reference store');
CREATE TABLE testonly_consents (
    consent_id TEXT PRIMARY KEY, subject_person_id TEXT NOT NULL, purposes TEXT NOT NULL,
    expires_at_ms INTEGER NOT NULL, revoked_at_ms INTEGER
);
CREATE TABLE testonly_reference_bindings (
    reference_id TEXT PRIMARY KEY, person_id TEXT NOT NULL, consent_id TEXT NOT NULL,
    source_intent_id TEXT NOT NULL, source_recording_id TEXT NOT NULL,
    extractor_namespace TEXT NOT NULL, extractor_fingerprint TEXT NOT NULL, extractor_dimension INTEGER NOT NULL,
    audio_deadline_ms INTEGER NOT NULL
);
CREATE TABLE {PAYLOAD_TABLE} (
    reference_id TEXT PRIMARY KEY REFERENCES testonly_reference_bindings(reference_id),
    fake_sealed_payload BLOB NOT NULL
);
CREATE TABLE testonly_tombstones (reference_id TEXT PRIMARY KEY, reason TEXT NOT NULL, ended_at_ms INTEGER NOT NULL);
CREATE TABLE testonly_applied_checkpoint (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1), sequence INTEGER NOT NULL, digest TEXT NOT NULL
);
"""


class SimulatedCrash(Exception):
    """Raised inside an open transaction to stand in for a process dying before COMMIT."""


def _synthetic_checkpoint(sequence: int) -> LedgerCheckpoint:
    # Not a hash of anything: a fixed-shape 64-hex label per sequence, so equal sequences compare equal.
    return LedgerCheckpoint(sequence=sequence, digest=f"{sequence:064x}")


class SyntheticExternalWitness:
    """In-memory stand-in for the authoritative revocation checkpoint. NOT a ledger and NOT durable.

    It lives in test memory, never in the SQLite file, so copying or restoring the file cannot roll it back.
    That separation is the only property the tests rely on.
    """

    def __init__(self) -> None:
        self._latest = _synthetic_checkpoint(0)

    def publish_stop(self) -> LedgerCheckpoint:
        """Records that a stop happened, before any local change, and returns the checkpoint it must reach."""
        self._latest = _synthetic_checkpoint(self._latest.sequence + 1)
        return self._latest

    def latest(self) -> LedgerCheckpoint:
        return self._latest


@dataclass(frozen=True)
class GateResult:
    decision: EligibilityDecision
    payload: bytes | None  # only set when the policy allowed the match


@contextmanager
def _transaction(conn: sqlite3.Connection, mode: str = "IMMEDIATE") -> Iterator[None]:
    conn.execute(f"BEGIN {mode}")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def create_testbed_db(path: Path) -> None:
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.executescript(_SCHEMA)
        conn.execute("INSERT INTO testonly_applied_checkpoint VALUES (1, 0, ?)", (_synthetic_checkpoint(0).digest,))


def open_testbed(path: Path) -> sqlite3.Connection:
    """A fresh connection, as after a restart. Autocommit mode so every transaction below is explicit."""
    return sqlite3.connect(path, isolation_level=None)


def record_synthetic_consent(conn: sqlite3.Connection, consent: ReuseConsent) -> None:
    with _transaction(conn):
        conn.execute(
            "INSERT INTO testonly_consents VALUES (?, ?, ?, ?, ?)",
            (consent.consent_id, consent.subject_person_id, ",".join(sorted(consent.purposes)),
             consent.expires_at_ms, consent.revoked_at_ms),
        )


# --- reads used by the decision (never touch the payload table) -------------------------------------------------

def _load_consent(conn: sqlite3.Connection, consent_id: str) -> ReuseConsent | None:
    row = conn.execute("SELECT * FROM testonly_consents WHERE consent_id = ?", (consent_id,)).fetchone()
    if row is None:
        return None
    return ReuseConsent(row[0], row[1], frozenset(row[2].split(",")), row[3], row[4])


def _binding_from_row(row: tuple) -> ReferenceBinding:
    return ReferenceBinding(row[0], row[1], row[2], row[3], row[4], ExtractorSpec(row[5], row[6], row[7]), row[8])


def _load_binding(conn: sqlite3.Connection, reference_id: str) -> ReferenceBinding | None:
    row = conn.execute("SELECT * FROM testonly_reference_bindings WHERE reference_id = ?", (reference_id,)).fetchone()
    return None if row is None else _binding_from_row(row)


def _load_live_bindings(conn: sqlite3.Connection) -> list[ReferenceBinding]:
    rows = conn.execute(
        "SELECT * FROM testonly_reference_bindings"
        " WHERE reference_id NOT IN (SELECT reference_id FROM testonly_tombstones) ORDER BY reference_id"
    ).fetchall()
    return [_binding_from_row(row) for row in rows]


def _load_tombstones(conn: sqlite3.Connection) -> list[ReferenceTombstone]:
    rows = conn.execute("SELECT reference_id, reason, ended_at_ms FROM testonly_tombstones").fetchall()
    return [ReferenceTombstone(*row) for row in rows]


def _load_applied(conn: sqlite3.Connection) -> LedgerCheckpoint:
    sequence, digest = conn.execute("SELECT sequence, digest FROM testonly_applied_checkpoint").fetchone()
    return LedgerCheckpoint(sequence=sequence, digest=digest)


def _evidence(conn: sqlite3.Connection, witness: SyntheticExternalWitness, now_ms: int) -> LedgerFreshnessEvidence:
    # The authoritative side comes from the witness at the decision time; the applied side from this DB file.
    return LedgerFreshnessEvidence(authoritative=witness.latest(), authoritative_read_at_ms=now_ms,
                                   applied=_load_applied(conn))


# --- lifecycle operations -----------------------------------------------------------------------------------------

def retain_reference(
    conn: sqlite3.Connection,
    reference: ReferenceBinding,
    payload: bytes,
    *,
    witness: SyntheticExternalWitness,
    now_ms: int,
    crash_between_writes: bool = False,
) -> EligibilityDecision:
    """Decides with freshly loaded consent, tombstones and inventory, then writes binding and payload in one commit."""
    with _transaction(conn):
        decision = check_retain(
            reference,
            _load_consent(conn, reference.consent_id),
            live_references=_load_live_bindings(conn),
            tombstones=_load_tombstones(conn),
            ledger=_evidence(conn, witness, now_ms),
            now_ms=now_ms,
        )
        if not decision.allowed:
            return decision
        extractor = reference.extractor
        conn.execute(
            "INSERT INTO testonly_reference_bindings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (reference.reference_id, reference.person_id, reference.consent_id, reference.source_intent_id,
             reference.source_recording_id, extractor.namespace, extractor.fingerprint, extractor.dimension,
             reference.audio_deadline_ms),
        )
        if crash_between_writes:
            raise SimulatedCrash
        conn.execute(f"INSERT INTO {PAYLOAD_TABLE} VALUES (?, ?)", (reference.reference_id, payload))
    return decision


def open_payload_for_match(
    conn: sqlite3.Connection,
    reference_id: str,
    request: MatchRequest,
    *,
    witness: SyntheticExternalWitness,
    now_ms: int,
) -> GateResult:
    """The eligibility gate. The payload table is read only after the policy allowed, in the same read snapshot."""
    with _transaction(conn, mode="DEFERRED"):
        binding = _load_binding(conn, reference_id)
        if binding is None:
            raise LookupError("no binding for the requested reference")
        decision = check_match(
            binding,
            _load_consent(conn, binding.consent_id),
            request=request,
            tombstones=_load_tombstones(conn),
            ledger=_evidence(conn, witness, now_ms),
            now_ms=now_ms,
        )
        if not decision.allowed:
            return GateResult(decision, None)
        (payload,) = conn.execute(
            f"SELECT fake_sealed_payload FROM {PAYLOAD_TABLE} WHERE reference_id = ?", (reference_id,)
        ).fetchone()
        return GateResult(decision, payload)


def _apply_stop(
    conn: sqlite3.Connection,
    target: LedgerCheckpoint,
    end_references: Callable[[], list[str]],
    reason: EndedReason,
    at_ms: int,
    *,
    crash_before_commit: bool,
    extra_update: Callable[[], None] = lambda: None,
) -> None:
    """One commit: tombstones, payload deletion and the applied checkpoint. Replaying an applied stop is a no-op."""
    with _transaction(conn):
        applied = _load_applied(conn)
        if applied == target:
            return
        if applied.sequence != target.sequence - 1:
            raise RuntimeError("stop applied out of order; reconcile with the authority first")
        extra_update()
        for reference_id in end_references():
            conn.execute("INSERT INTO testonly_tombstones VALUES (?, ?, ?)", (reference_id, reason, at_ms))
            conn.execute(f"DELETE FROM {PAYLOAD_TABLE} WHERE reference_id = ?", (reference_id,))
        conn.execute("UPDATE testonly_applied_checkpoint SET sequence = ?, digest = ?", (target.sequence, target.digest))
        if crash_before_commit:
            raise SimulatedCrash


def revoke_consent(
    conn: sqlite3.Connection, consent_id: str, target: LedgerCheckpoint, *, at_ms: int, crash_before_commit: bool = False
) -> None:
    def live_of_consent() -> list[str]:
        return [b.reference_id for b in _load_live_bindings(conn) if b.consent_id == consent_id]

    def mark_revoked() -> None:
        conn.execute("UPDATE testonly_consents SET revoked_at_ms = ? WHERE consent_id = ?", (at_ms, consent_id))

    _apply_stop(conn, target, live_of_consent, "consent_revoked", at_ms,
                crash_before_commit=crash_before_commit, extra_update=mark_revoked)


def erase_reference(
    conn: sqlite3.Connection, reference_id: str, target: LedgerCheckpoint, *, at_ms: int, crash_before_commit: bool = False
) -> None:
    _apply_stop(conn, target, lambda: [reference_id], "erased", at_ms, crash_before_commit=crash_before_commit)


# --- fixtures and helpers -------------------------------------------------------------------------------------------

def binding(reference_id: str = REF_1, recording_id: str = REC_1, consent_id: str = CONSENT,
            audio_deadline_ms: int = NOW_MS + 240 * HOUR_MS) -> ReferenceBinding:
    return ReferenceBinding(reference_id, PERSON, consent_id, "vri_" + reference_id[4:], recording_id, EXTRACTOR,
                            audio_deadline_ms)


def consent(consent_id: str = CONSENT, expires_at_ms: int = NOW_MS + 24 * HOUR_MS) -> ReuseConsent:
    purposes = frozenset({PURPOSE_RETAIN_REFERENCE, PURPOSE_SUGGEST_FOR_HUMAN_REVIEW})
    return ReuseConsent(consent_id, PERSON, purposes, expires_at_ms, None)


def payload_rows(path: Path) -> dict[str, bytes]:
    """Reads the payload table directly, BYPASSING the gate, to show what physically sits in a file."""
    with closing(open_testbed(path)) as conn:
        return dict(conn.execute(f"SELECT reference_id, fake_sealed_payload FROM {PAYLOAD_TABLE}").fetchall())


def gate(path: Path, reference_id: str, witness: SyntheticExternalWitness, *, now_ms: int = NOW_MS) -> GateResult:
    """Opens a fresh connection (a restart), runs the gate, and asserts the payload is read only when allowed."""
    statements: list[str] = []
    with closing(open_testbed(path)) as conn:
        conn.set_trace_callback(statements.append)
        result = open_payload_for_match(conn, reference_id, SUGGEST, witness=witness, now_ms=now_ms)
    touched_payload = any(PAYLOAD_TABLE in statement for statement in statements)
    assert touched_payload == result.decision.allowed
    return result


def snapshot(source: Path, destination: Path) -> None:
    """A consistent copy of the whole file, standing in for a database backup."""
    with closing(open_testbed(source)) as src, closing(open_testbed(destination)) as dst:
        src.backup(dst)


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "testonly-reference-store.sqlite3"
    create_testbed_db(path)
    with closing(open_testbed(path)) as conn:
        record_synthetic_consent(conn, consent())
    return path


@pytest.fixture
def witness() -> SyntheticExternalWitness:
    return SyntheticExternalWitness()


def retain_two(db: Path, witness: SyntheticExternalWitness) -> None:
    with closing(open_testbed(db)) as conn:
        for ref, rec, payload in ((REF_1, REC_1, DUMMY_PAYLOAD_1), (REF_2, REC_2, DUMMY_PAYLOAD_2)):
            assert retain_reference(conn, binding(ref, rec), payload, witness=witness, now_ms=NOW_MS).allowed


# --- tests ------------------------------------------------------------------------------------------------------------

def test_retained_payload_opens_through_gate_after_reconnecting(db, witness):
    retain_two(db, witness)

    result = gate(db, REF_1, witness)

    assert result == GateResult(EligibilityDecision(True, ALLOWED), DUMMY_PAYLOAD_1)


def test_retain_refused_by_policy_writes_nothing(db, witness):
    with closing(open_testbed(db)) as conn:
        decision = retain_reference(conn, binding(consent_id=OTHER_CONSENT), DUMMY_PAYLOAD_1,
                                    witness=witness, now_ms=NOW_MS)

    assert decision.code == "reuse_consent_missing"
    with closing(open_testbed(db)) as conn:
        assert _load_binding(conn, REF_1) is None
    assert payload_rows(db) == {}


def test_crash_between_binding_and_payload_leaves_neither(db, witness):
    with closing(open_testbed(db)) as conn, pytest.raises(SimulatedCrash):
        retain_reference(conn, binding(), DUMMY_PAYLOAD_1, witness=witness, now_ms=NOW_MS, crash_between_writes=True)

    with closing(open_testbed(db)) as conn:
        assert _load_binding(conn, REF_1) is None
    assert payload_rows(db) == {}


def test_expired_consent_is_refused_before_payload_is_read(db, witness):
    retain_two(db, witness)

    result = gate(db, REF_1, witness, now_ms=NOW_MS + 24 * HOUR_MS)  # expiry is exclusive

    assert (result.decision.code, result.payload) == ("reuse_consent_expired", None)


def test_audio_deadline_ends_access_even_with_a_longer_consent(tmp_path, witness):
    # The reference must not outlive its source audio: no retention exception exists.
    path = tmp_path / "testonly-audio-deadline.sqlite3"
    create_testbed_db(path)
    with closing(open_testbed(path)) as conn:
        record_synthetic_consent(conn, consent(expires_at_ms=NOW_MS + 480 * HOUR_MS))
        assert retain_reference(conn, binding(audio_deadline_ms=NOW_MS + HOUR_MS), DUMMY_PAYLOAD_1,
                                witness=witness, now_ms=NOW_MS).allowed

    result = gate(path, REF_1, witness, now_ms=NOW_MS + HOUR_MS)

    assert (result.decision.code, result.payload) == ("audio_expired", None)


def test_revocation_tombstones_and_deletes_payloads_in_one_commit(db, witness):
    retain_two(db, witness)
    target = witness.publish_stop()

    with closing(open_testbed(db)) as conn:
        revoke_consent(conn, CONSENT, target, at_ms=NOW_MS)

    assert payload_rows(db) == {}
    for reference_id in (REF_1, REF_2):
        result = gate(db, reference_id, witness)
        assert (result.decision.code, result.payload) == ("reference_ended", None)


def test_erasure_ends_one_reference_and_leaves_the_other_usable(db, witness):
    retain_two(db, witness)
    target = witness.publish_stop()

    with closing(open_testbed(db)) as conn:
        erase_reference(conn, REF_1, target, at_ms=NOW_MS)

    assert payload_rows(db) == {REF_2: DUMMY_PAYLOAD_2}
    assert gate(db, REF_1, witness).decision.code == "reference_ended"
    assert gate(db, REF_2, witness).payload == DUMMY_PAYLOAD_2


def test_crash_during_revocation_rolls_back_and_access_stays_closed_until_replayed(db, witness):
    retain_two(db, witness)
    target = witness.publish_stop()  # the authority records the stop first

    with closing(open_testbed(db)) as conn, pytest.raises(SimulatedCrash):
        revoke_consent(conn, CONSENT, target, at_ms=NOW_MS, crash_before_commit=True)

    # Rolled back: the payloads are still in the file, but the ledger lags the witness, so nothing opens.
    assert payload_rows(db) == {REF_1: DUMMY_PAYLOAD_1, REF_2: DUMMY_PAYLOAD_2}
    with closing(open_testbed(db)) as conn:
        assert _load_consent(conn, CONSENT) == consent()
        assert _load_tombstones(conn) == []
        assert _load_applied(conn) == _synthetic_checkpoint(0)
    assert gate(db, REF_1, witness).decision.code == "ledger_not_current"

    with closing(open_testbed(db)) as conn:
        revoke_consent(conn, CONSENT, target, at_ms=NOW_MS)  # recovery replays the same stop
        revoke_consent(conn, CONSENT, target, at_ms=NOW_MS)  # a second replay changes nothing

    assert payload_rows(db) == {}
    assert gate(db, REF_1, witness).decision.code == "reference_ended"


def test_restored_pre_revocation_snapshot_is_refused_by_the_gate(db, witness, tmp_path):
    retain_two(db, witness)
    backup = tmp_path / "testonly-pre-revocation-backup.sqlite3"
    snapshot(db, backup)
    target = witness.publish_stop()
    with closing(open_testbed(db)) as conn:
        revoke_consent(conn, CONSENT, target, at_ms=NOW_MS)

    restored = tmp_path / "testonly-restored.sqlite3"
    snapshot(backup, restored)
    result = gate(restored, REF_1, witness)

    assert (result.decision.code, result.payload) == ("ledger_not_current", None)
    # BOUNDARY: the stale dummy bytes are physically back in the restored file. Only the gate refuses them;
    # nothing seals or authenticates the payload, and nothing stops a reader that bypasses the gate.
    assert payload_rows(restored) == {REF_1: DUMMY_PAYLOAD_1, REF_2: DUMMY_PAYLOAD_2}


def test_boundary_restored_copy_vouching_for_itself_is_not_detected(db, witness, tmp_path):
    """BOUNDARY: freshness holds only if the authoritative checkpoint comes from outside the restored files.

    Here the restored file's own applied checkpoint is passed off as authoritative, read "now". The policy
    cannot tell and allows. This test documents the gap; the fixture does not close it.
    """
    retain_two(db, witness)
    backup = tmp_path / "testonly-pre-revocation-backup.sqlite3"
    snapshot(db, backup)
    witness.publish_stop()

    with closing(open_testbed(backup)) as conn:
        self_vouching = SyntheticExternalWitness()  # a second "authority" that never saw the stop
        result = open_payload_for_match(conn, REF_1, SUGGEST, witness=self_vouching, now_ms=NOW_MS)

    assert result.decision.allowed and result.payload == DUMMY_PAYLOAD_1
