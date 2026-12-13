"""SYNTHETIC-only tests for the encrypted voice reference store slice (agentch/voice_reference_store.py).

Every store is a new SQLite file under ``tmp_path``. The payload is a fixed ASCII dummy, not a vector; each test
uses an ephemeral random key that is never written anywhere. ``FakeTrustedSource`` and ``FakeClock`` are
independent in-memory test fakes, kept outside the SQLite file so copying or restoring the file cannot change them.
Consent rows and applied stops are written by raw SQL here, as controlled fixtures: the library does not implement
provisioning, and stop application through the witness is tested in test_voice_reference_revocation_witness.py.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest

if os.environ.get("AGENTCH_REQUIRE_VOICE_REFERENCES") == "1":
    import cryptography.hazmat.primitives.ciphers.aead  # noqa: F401  (fail, never skip, when required)
else:
    pytest.importorskip("cryptography.hazmat.primitives.ciphers.aead")

from agentch import voice_reference_store as store_module  # noqa: E402
from agentch.voice_match_preview import ExtractorSpec  # noqa: E402
from agentch.voice_reference_eligibility import (  # noqa: E402
    PURPOSE_RETAIN_REFERENCE,
    PURPOSE_SUGGEST_FOR_HUMAN_REVIEW,
    LedgerCheckpoint,
    MatchRequest,
    ReferenceBinding,
)
from agentch.voice_reference_store import (  # noqa: E402
    ENVELOPE_TABLE,
    MAX_TRUSTED_STAMP_AGE_MS,
    ReferenceStore,
    ReferenceStoreError,
    TrustedCheckpointStamp,
    initialize_reference_store,
    open_reference_store,
)

NOW_MS = 1_700_000_000_000
HOUR_MS = 3_600_000
STORE_ID = "vrs_" + "5" * 32
OTHER_STORE_ID = "vrs_" + "6" * 32
KEY_ID = "test-key-a"
EXTRACTOR = ExtractorSpec(namespace="synthetic.voice.v1", fingerprint="ab" * 16, dimension=8)
PERSON = "per_" + "1" * 32
CONSENT = "vrc_" + "1" * 32
REF_1 = "vrr_" + "1" * 32
REF_2 = "vrr_" + "2" * 32
SUGGEST = MatchRequest(PURPOSE_SUGGEST_FOR_HUMAN_REVIEW, "rec_" + "cc" * 16, EXTRACTOR)
PAYLOAD = b"TEST-ONLY-OPAQUE-DUMMY-PAYLOAD-1"  # not a vector, not derived from anything
CONSENT_EXPIRES_MS = NOW_MS + 24 * HOUR_MS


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
        self.store_id = STORE_ID
        self.lag_ms = 0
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
        return TrustedCheckpointStamp(self.store_id, self.latest, self.clock.now_ms - self.lag_ms)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def source(clock: FakeClock) -> FakeTrustedSource:
    return FakeTrustedSource(clock)


@pytest.fixture
def key() -> bytes:
    return os.urandom(32)  # ephemeral TEST-ONLY key, never persisted


@pytest.fixture
def db(tmp_path: Path, source: FakeTrustedSource, clock: FakeClock) -> Path:
    path = tmp_path / "testonly-voice-reference-store.sqlite3"
    initialize_reference_store(path, store_id=STORE_ID, trusted_source=source, clock_ms=clock)
    _raw(path, "INSERT INTO vrs_consents VALUES (?, ?, ?, ?, NULL)",
         (CONSENT, PERSON, f"{PURPOSE_RETAIN_REFERENCE},{PURPOSE_SUGGEST_FOR_HUMAN_REVIEW}", CONSENT_EXPIRES_MS))
    return path


def binding(reference_id: str = REF_1, recording: str = "rec_" + "a1" * 16) -> ReferenceBinding:
    return ReferenceBinding(reference_id, PERSON, CONSENT, "vri_" + reference_id[4:], recording, EXTRACTOR,
                            NOW_MS + 240 * HOUR_MS)


def _raw(path: Path, sql: str, params: tuple = ()) -> list[tuple]:
    """Controlled fixture access that BYPASSES the library, to set up or inspect the file directly."""
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        return conn.execute(sql, params).fetchall()


def _open(path: Path, source: FakeTrustedSource, clock: FakeClock) -> ReferenceStore:
    return open_reference_store(path, store_id=STORE_ID, trusted_source=source, clock_ms=clock)


def _retain(path: Path, source, clock, key: bytes, *bindings: ReferenceBinding) -> None:
    with _open(path, source, clock) as store:
        for item in bindings or (binding(),):
            assert store.retain(item, PAYLOAD, key=key, key_id=KEY_ID).allowed


def _traced_open(path: Path, source, clock, key: bytes, monkeypatch, reference_id: str = REF_1):
    """Opens with a fresh connection, recording every SQL statement and every decrypt attempt."""
    statements: list[str] = []
    decrypts: list[int] = []
    real_open = store_module.open_reference_payload

    def counting_open(*args, **kwargs):
        decrypts.append(1)
        return real_open(*args, **kwargs)

    monkeypatch.setattr(store_module, "open_reference_payload", counting_open)
    with _open(path, source, clock) as store:
        store._conn.set_trace_callback(statements.append)
        result = store.open_for_match(reference_id, SUGGEST, key=key, key_id=KEY_ID)
    selected_envelope = any(ENVELOPE_TABLE in statement for statement in statements)
    return result, selected_envelope, bool(decrypts)


def _row_counts(path: Path) -> tuple[int, int]:
    return (_raw(path, "SELECT count(*) FROM vrs_references")[0][0],
            _raw(path, f"SELECT count(*) FROM {ENVELOPE_TABLE}")[0][0])


def _assert_denied_without_envelope_access(outcome, code: str) -> None:
    result, selected_envelope, decrypted = outcome
    assert (result.decision.allowed, result.decision.code, result.payload) == (False, code, None)
    assert not selected_envelope and not decrypted


# --- round trip and at-rest contents ------------------------------------------------------------------------------

def test_round_trip_after_reconnecting(db, source, clock, key, monkeypatch):
    _retain(db, source, clock, key)

    result, selected_envelope, decrypted = _traced_open(db, source, clock, key, monkeypatch)

    assert (result.decision.allowed, result.payload) == (True, PAYLOAD)
    assert selected_envelope and decrypted


def test_raw_file_holds_only_the_envelope_never_the_plaintext_or_key(db, source, clock, key):
    _retain(db, source, clock, key)

    assert PAYLOAD not in db.read_bytes() and key not in db.read_bytes()
    (envelope,) = _raw(db, f"SELECT envelope FROM {ENVELOPE_TABLE}")[0]
    assert envelope.startswith(b"AGVR") and PAYLOAD not in envelope
    assert _raw(db, "SELECT key_id FROM vrs_references") == [(KEY_ID,)]


def test_wrong_key_is_rejected(db, source, clock, key, monkeypatch):
    _retain(db, source, clock, key)

    result, _, decrypted = _traced_open(db, source, clock, os.urandom(32), monkeypatch)

    assert (result.decision.code, result.payload, decrypted) == ("envelope_rejected", None, True)


def test_tampered_envelope_is_rejected(db, source, clock, key, monkeypatch):
    _retain(db, source, clock, key)
    (envelope,) = _raw(db, f"SELECT envelope FROM {ENVELOPE_TABLE}")[0]
    tampered = envelope[:-1] + bytes([envelope[-1] ^ 0x01])
    _raw(db, f"UPDATE {ENVELOPE_TABLE} SET envelope = ?", (tampered,))

    result, _, _ = _traced_open(db, source, clock, key, monkeypatch)

    assert (result.decision.code, result.payload) == ("envelope_rejected", None)


def test_non_blob_envelope_is_refused_before_selecting_bytes(db, source, clock, key, monkeypatch):
    _retain(db, source, clock, key)
    # The schema CHECK refuses such rows; a file edited outside the library can still hold one.
    with closing(sqlite3.connect(db, isolation_level=None)) as conn:
        conn.execute("PRAGMA ignore_check_constraints = ON")
        conn.execute(f"UPDATE {ENVELOPE_TABLE} SET envelope = 'not a blob'")

    result, _, decrypted = _traced_open(db, source, clock, key, monkeypatch)

    assert (result.decision.code, result.payload, decrypted) == ("envelope_invalid", None, False)


# --- denial paths never select the envelope or decrypt ------------------------------------------------------------

@pytest.mark.parametrize(
    ("break_witness", "code"),
    [
        (lambda s: setattr(s, "failure", ConnectionError("synthetic outage")), "trusted_stamp_unavailable"),
        (lambda s: setattr(s, "read_stamp", lambda _store_id: None), "trusted_stamp_invalid"),
        (lambda s: setattr(s, "store_id", OTHER_STORE_ID), "trusted_stamp_invalid"),
        (lambda s: setattr(s, "lag_ms", MAX_TRUSTED_STAMP_AGE_MS + 1), "trusted_stamp_stale"),
        (lambda s: setattr(s, "lag_ms", -1), "trusted_stamp_stale"),  # a stamp from the local future
        (lambda s: setattr(s, "latest", LedgerCheckpoint(0, "f" * 64)), "checkpoint_mismatch"),
        (lambda s: setattr(s, "latest", _checkpoint(1)), "store_behind_authority"),
    ],
    ids=["raises", "not-a-stamp", "other-store", "stale", "future", "digest-mismatch", "authority-ahead"],
)
def test_unusable_witness_denies_without_envelope_access(db, source, clock, key, monkeypatch, break_witness, code):
    _retain(db, source, clock, key)
    break_witness(source)

    _assert_denied_without_envelope_access(_traced_open(db, source, clock, key, monkeypatch), code)


def test_unknown_reference_denies_without_envelope_access(db, source, clock, key, monkeypatch):
    _retain(db, source, clock, key)

    outcome = _traced_open(db, source, clock, key, monkeypatch, reference_id=REF_2)

    _assert_denied_without_envelope_access(outcome, "reference_unknown")


def test_policy_refusal_denies_without_envelope_access(db, source, clock, key, monkeypatch):
    _retain(db, source, clock, key)
    _raw(db, "UPDATE vrs_consents SET revoked_at_ms = ?", (NOW_MS,))

    _assert_denied_without_envelope_access(_traced_open(db, source, clock, key, monkeypatch), "reuse_consent_revoked")


def test_local_clock_past_expiry_denies_even_if_the_stamp_predates_it(db, source, clock, key, monkeypatch):
    _retain(db, source, clock, key)
    clock.now_ms = CONSENT_EXPIRES_MS
    source.lag_ms = 1  # the policy runs at the stamp's own time, one millisecond before expiry

    _assert_denied_without_envelope_access(_traced_open(db, source, clock, key, monkeypatch), "reuse_consent_expired")


def test_mismatched_key_id_denies_without_selecting_the_envelope(db, source, clock, key, monkeypatch):
    _retain(db, source, clock, key)
    _raw(db, "UPDATE vrs_references SET key_id = 'test-key-b'")

    _assert_denied_without_envelope_access(_traced_open(db, source, clock, key, monkeypatch), "envelope_rejected")


# --- restore and mid-read stops ---------------------------------------------------------------------------------

def test_restored_older_copy_is_denied_by_an_independently_newer_stamp(db, source, clock, key, monkeypatch, tmp_path):
    _retain(db, source, clock, key)
    backup = tmp_path / "testonly-backup.sqlite3"
    with closing(sqlite3.connect(db)) as live, closing(sqlite3.connect(backup)) as copy:
        live.backup(copy)
    source.publish_stop()  # the authority advances; only the live file applies it (controlled fixture)
    _raw(db, f"DELETE FROM {ENVELOPE_TABLE}")
    _raw(db, "UPDATE vrs_applied_checkpoint SET sequence = 1, digest = ?", (_checkpoint(1).digest,))

    outcome = _traced_open(backup, source, clock, key, monkeypatch)

    _assert_denied_without_envelope_access(outcome, "store_behind_authority")
    # BOUNDARY: the restored file still physically holds the old envelope; only this check refuses it.
    assert _row_counts(backup) == (1, 1)


def test_stop_published_during_the_read_suppresses_delivery(db, source, clock, key, monkeypatch):
    _retain(db, source, clock, key)
    source.reads = 0
    source.before_read = lambda read_number: source.publish_stop() if read_number == 2 else None

    result, selected_envelope, decrypted = _traced_open(db, source, clock, key, monkeypatch)

    assert selected_envelope and decrypted  # the first check allowed, so the envelope was opened ...
    assert (result.decision.code, result.payload) == ("store_behind_authority", None)  # ... but not returned


def test_expiry_reached_during_the_read_suppresses_delivery(db, source, clock, key, monkeypatch):
    _retain(db, source, clock, key)
    source.reads = 0

    def expire_on_recheck(read_number: int) -> None:
        if read_number == 2:
            clock.now_ms = CONSENT_EXPIRES_MS

    source.before_read = expire_on_recheck

    result, _, _ = _traced_open(db, source, clock, key, monkeypatch)

    assert (result.decision.code, result.payload) == ("reuse_consent_expired", None)


# --- writes are atomic and authorized ---------------------------------------------------------------------------

def test_refused_retain_writes_nothing(db, source, clock, key):
    _raw(db, "DELETE FROM vrs_consents")
    with _open(db, source, clock) as store:
        decision = store.retain(binding(), PAYLOAD, key=key, key_id=KEY_ID)

    assert decision.code == "reuse_consent_missing"
    assert _row_counts(db) == (0, 0)


def test_stop_before_commit_rolls_back_metadata_and_envelope(db, source, clock, key):
    source.reads = 0
    source.before_read = lambda read_number: source.publish_stop() if read_number == 2 else None
    with _open(db, source, clock) as store:
        decision = store.retain(binding(), PAYLOAD, key=key, key_id=KEY_ID)

    assert decision.code == "store_behind_authority"
    assert _row_counts(db) == (0, 0)


def test_witness_failure_before_commit_rolls_back(db, source, clock, key):
    source.reads = 0

    def fail_on_recheck(read_number: int) -> None:
        if read_number == 2:
            source.failure = TimeoutError("synthetic timeout")

    source.before_read = fail_on_recheck
    with _open(db, source, clock) as store:
        decision = store.retain(binding(), PAYLOAD, key=key, key_id=KEY_ID)

    assert decision.code == "trusted_stamp_unavailable"
    assert _row_counts(db) == (0, 0)


class SimulatedProcessStop(BaseException):
    """Not an Exception, so it escapes the trusted-source guard, like a process stopping mid-transaction."""


def test_interruption_after_inserts_rolls_back(db, source, clock, key):
    source.reads = 0

    def stop_on_recheck(read_number: int) -> None:
        if read_number == 2:
            raise SimulatedProcessStop

    source.before_read = stop_on_recheck
    with _open(db, source, clock) as store, pytest.raises(SimulatedProcessStop):
        store.retain(binding(), PAYLOAD, key=key, key_id=KEY_ID)

    assert _row_counts(db) == (0, 0)


# --- explicit initialization; open never creates or repairs ------------------------------------------------------

def test_open_never_creates_a_missing_file(tmp_path, source, clock):
    missing = tmp_path / "missing.sqlite3"

    with pytest.raises(ReferenceStoreError) as raised:
        open_reference_store(missing, store_id=STORE_ID, trusted_source=source, clock_ms=clock)

    assert not missing.exists() and str(tmp_path) not in str(raised.value)


def test_initialize_refuses_an_existing_file_and_leaves_it_untouched(tmp_path, source, clock):
    existing = tmp_path / "existing.sqlite3"
    _raw(existing, "CREATE TABLE unrelated (x)")
    before = existing.read_bytes()

    with pytest.raises(ReferenceStoreError):
        initialize_reference_store(existing, store_id=STORE_ID, trusted_source=source, clock_ms=clock)

    assert existing.read_bytes() == before


def test_initialize_without_a_usable_stamp_creates_nothing(tmp_path, source, clock):
    source.failure = ConnectionError("synthetic outage")
    path = tmp_path / "never.sqlite3"

    with pytest.raises(ReferenceStoreError):
        initialize_reference_store(path, store_id=STORE_ID, trusted_source=source, clock_ms=clock)

    assert not path.exists()


def test_open_refuses_a_foreign_schema(tmp_path, source, clock):
    foreign = tmp_path / "foreign.sqlite3"
    _raw(foreign, "CREATE TABLE recordings (id TEXT)")

    with pytest.raises(ReferenceStoreError):
        open_reference_store(foreign, store_id=STORE_ID, trusted_source=source, clock_ms=clock)


def test_open_refuses_another_store_id(db, source, clock):
    with pytest.raises(ReferenceStoreError):
        open_reference_store(db, store_id=OTHER_STORE_ID, trusted_source=source, clock_ms=clock)


def test_missing_checkpoint_is_refused_and_not_repaired(db, source, clock):
    _raw(db, "DELETE FROM vrs_applied_checkpoint")

    with pytest.raises(ReferenceStoreError):
        _open(db, source, clock)

    assert _raw(db, "SELECT count(*) FROM vrs_applied_checkpoint") == [(0,)]


def test_busy_commit_rolls_back_and_allows_retry(db, source, clock, key):
    with _open(db, source, clock) as store, closing(sqlite3.connect(db, isolation_level=None)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM vrs_consents").fetchall()
        store._conn.execute("PRAGMA busy_timeout = 0")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            store.retain(binding(), PAYLOAD, key=key, key_id=KEY_ID)
        assert not store._conn.in_transaction
        reader.execute("COMMIT")
        assert _row_counts(db) == (0, 0)
        assert store.retain(binding(), PAYLOAD, key=key, key_id=KEY_ID).allowed


def test_checkpoint_deleted_after_connect_denies_without_payload_access(db, source, clock, key):
    _retain(db, source, clock, key, binding())
    with _open(db, source, clock) as store:
        _raw(db, "DELETE FROM vrs_applied_checkpoint")
        statements = []
        store._conn.set_trace_callback(statements.append)
        result = store.open_for_match(REF_1, SUGGEST, key=key, key_id=KEY_ID)
        assert result.decision.code == "stored_metadata_invalid" and result.payload is None
        assert not any(ENVELOPE_TABLE in statement for statement in statements)
