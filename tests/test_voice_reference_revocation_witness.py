"""TEST-ONLY SQLite revocation witness and recovery tests for the encrypted voice reference store (Issue #66).

NOT A PRODUCTION WITNESS, LEDGER OR AUTHORITY. Nothing in agentch/ imports this file and it must not be copied there.

The model these tests exercise, and nothing more:

* Two separate SQLite files under ``tmp_path`` on one host: the data file of the real encrypted ``ReferenceStore``
  (agentch/voice_reference_store.py) and an explicitly initialized witness file. Payloads are a fixed ASCII dummy,
  the key is a fixed test-only constant, and every id is synthetic.
* The witness has one append-only event type, ``consent_revoked`` (one consent per event). Each event has a
  committed sequence, a time from the injected clock, the previous digest and its own SHA-256 digest over a
  canonical encoding. The chain detects damaged or reordered rows inside the witness file. It is NOT
  authentication: anyone who can write the file can recompute every digest.
* ``revoke_consent`` (the test entry point) commits the event to the witness first. It then applies the event to the
  data file in one controlled fixture transaction: tombstones, consent revocation, envelope deletion and the applied
  checkpoint commit together. ``replay_revocations`` applies the missing events, by exact event and order.
* A "crash" is an exception that leaves the transaction uncommitted and closes the connection. A "restart" opens
  new connections to both files. Neither is a killed OS process or a power loss.

Boundary: both files can be restored together on the same host. That restore is not detected (see the last test),
so this fixture cannot attest monotonicity.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from test_voice_reference_store import (  # also skips or fails this module without the voice-references extra
    CONSENT,
    CONSENT_EXPIRES_MS,
    KEY_ID,
    NOW_MS,
    OTHER_STORE_ID,
    PAYLOAD,
    PERSON,
    REF_1,
    REF_2,
    STORE_ID,
    FakeClock,
    SimulatedProcessStop,
    _assert_denied_without_envelope_access,
    _open,
    _raw,
    _retain,
    _row_counts,
    _traced_open,
    binding,
)

from agentch.voice_reference_eligibility import (
    CONSENT_ID_PATTERN,
    PURPOSE_RETAIN_REFERENCE,
    PURPOSE_SUGGEST_FOR_HUMAN_REVIEW,
    LedgerCheckpoint,
)
from agentch.voice_reference_store import ENVELOPE_TABLE, TrustedCheckpointStamp, initialize_reference_store

TEST_ONLY_KEY = b"\x11" * 32  # fixed TEST-ONLY key; it protects nothing real
OTHER_CONSENT = "vrc_" + "2" * 32
WITNESS_SCHEMA_VERSION = 1
EVENT_CONSENT_REVOKED = "consent_revoked"
_DIGEST_DOMAIN = "agentch.testonly.revocation-witness.v1"
_CONSENT_ID = re.compile(CONSENT_ID_PATTERN)
_WITNESS_SCHEMA = (
    "CREATE TABLE wtn_meta (singleton INTEGER PRIMARY KEY CHECK (singleton = 1), schema_version INTEGER NOT NULL,"
    " store_id TEXT NOT NULL, genesis_digest TEXT NOT NULL, initialized_at_ms INTEGER NOT NULL)",
    "CREATE TABLE wtn_events (sequence INTEGER PRIMARY KEY CHECK (sequence >= 1),"
    " event_type TEXT NOT NULL CHECK (event_type = 'consent_revoked'), consent_id TEXT NOT NULL,"
    " revoked_at_ms INTEGER NOT NULL, previous_digest TEXT NOT NULL, digest TEXT NOT NULL UNIQUE)",
    "CREATE TRIGGER wtn_events_no_update BEFORE UPDATE ON wtn_events"
    " BEGIN SELECT RAISE(ABORT, 'witness events are append-only'); END",
    "CREATE TRIGGER wtn_events_no_delete BEFORE DELETE ON wtn_events"
    " BEGIN SELECT RAISE(ABORT, 'witness events are append-only'); END",
)
_WITNESS_OBJECTS = frozenset({("table", "wtn_meta"), ("table", "wtn_events"),
                              ("trigger", "wtn_events_no_update"), ("trigger", "wtn_events_no_delete")})


class WitnessError(RuntimeError):
    """The witness file is missing, foreign or malformed. Nothing is created, repaired or re-initialized."""


class ReplayRefused(RuntimeError):
    """The data file's applied checkpoint does not continue the witness chain. Nothing is applied."""


@dataclass(frozen=True)
class RevocationEvent:
    sequence: int
    consent_id: str
    revoked_at_ms: int     # from the injected clock at append time
    previous_digest: str   # the genesis digest for sequence 1
    digest: str            # SHA-256 over the canonical fields; integrity inside the file, not authentication

    @property
    def checkpoint(self) -> LedgerCheckpoint:
        return LedgerCheckpoint(self.sequence, self.digest)


def _digest(fields: dict[str, object]) -> str:
    canonical = json.dumps({"domain": _DIGEST_DOMAIN, **fields}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _genesis_digest(store_id: str, initialized_at_ms: int) -> str:
    return _digest({"kind": "genesis", "store_id": store_id, "initialized_at_ms": initialized_at_ms})


def _event_digest(store_id: str, sequence: int, consent_id: str, revoked_at_ms: int, previous_digest: str) -> str:
    return _digest({"kind": EVENT_CONSENT_REVOKED, "store_id": store_id, "sequence": sequence,
                    "consent_id": consent_id, "revoked_at_ms": revoked_at_ms, "previous_digest": previous_digest})


def _is_ms(value: object) -> bool:
    return type(value) is int and value >= 0


def _require_distinct_files(witness_path: Path, store_path: Path) -> None:
    witness, store = Path(witness_path).resolve(), Path(store_path).resolve()
    if witness == store or (witness.exists() and store.exists() and os.path.samefile(witness, store)):
        raise WitnessError("witness and data store must be different files")


def _connect_existing(path: Path) -> sqlite3.Connection:
    """mode=rw never creates a file. synchronous=FULL so a returned COMMIT is on disk as far as SQLite can tell."""
    conn = None
    try:
        conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=rw", uri=True, isolation_level=None)
        conn.execute("PRAGMA synchronous = FULL")
        conn.execute("PRAGMA trusted_schema = OFF")
    except sqlite3.Error:
        if conn is not None:
            conn.close()
        raise WitnessError("witness file cannot be opened") from None
    return conn


def initialize_witness(path: Path, *, store_id: str, store_path: Path, clock_ms: Callable[[], int]) -> None:
    """Creates a NEW witness file whose sequence-0 digest names ``store_id``. Refuses any existing path."""
    _require_distinct_files(path, store_path)
    initialized_at_ms = clock_ms()
    try:
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        raise WitnessError("path already exists; a witness is initialized only once") from None
    with closing(_connect_existing(path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        for statement in _WITNESS_SCHEMA:
            conn.execute(statement)
        conn.execute("INSERT INTO wtn_meta VALUES (1, ?, ?, ?, ?)", (WITNESS_SCHEMA_VERSION, store_id,
                     _genesis_digest(store_id, initialized_at_ms), initialized_at_ms))
        conn.execute("COMMIT")


def open_witness(
    path: Path, *, store_id: str, store_path: Path, clock_ms: Callable[[], int]
) -> SqliteRevocationWitness:
    """Opens an initialized witness after validating the whole chain. Never creates or repairs anything."""
    _require_distinct_files(path, store_path)
    witness = SqliteRevocationWitness(_connect_existing(path), store_id, clock_ms)
    try:
        witness.history()
    except BaseException:
        witness.close()
        raise
    return witness


class SqliteRevocationWitness:
    """TEST-ONLY witness over one SQLite file. Also serves as the store's ``TrustedCheckpointSource``."""

    def __init__(self, conn: sqlite3.Connection, store_id: str, clock_ms: Callable[[], int]) -> None:
        self._conn = conn
        self._store_id = store_id
        self._clock_ms = clock_ms

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SqliteRevocationWitness:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def append_revocation(self, consent_id: str) -> RevocationEvent:
        """Commits one consent_revoked event after the current head, in one short write transaction."""
        if not isinstance(consent_id, str) or not _CONSENT_ID.fullmatch(consent_id):
            raise ValueError(f"consent_id must match {CONSENT_ID_PATTERN}")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            head = self._checkpoints(*self._read_verified())[-1]
            sequence, revoked_at_ms = head.sequence + 1, self._clock_ms()
            event = RevocationEvent(sequence, consent_id, revoked_at_ms, head.digest,
                                    _event_digest(self._store_id, sequence, consent_id, revoked_at_ms, head.digest))
            self._conn.execute("INSERT INTO wtn_events VALUES (?, ?, ?, ?, ?, ?)", (event.sequence,
                               EVENT_CONSENT_REVOKED, consent_id, revoked_at_ms, event.previous_digest, event.digest))
            self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        return event

    def history(self) -> tuple[list[LedgerCheckpoint], list[RevocationEvent]]:
        """Checkpoints indexed by sequence (0 is the genesis) and the events, from one validated read snapshot."""
        self._conn.execute("BEGIN DEFERRED")
        try:
            genesis, events = self._read_verified()
        finally:
            self._conn.execute("COMMIT")  # read-only: ends the snapshot
        return self._checkpoints(genesis, events), events

    def read_stamp(self, store_id: str) -> TrustedCheckpointStamp:
        if store_id != self._store_id:
            raise WitnessError("witness belongs to another store")
        checkpoints, _ = self.history()
        return TrustedCheckpointStamp(self._store_id, checkpoints[-1], self._clock_ms())

    @staticmethod
    def _checkpoints(genesis: str, events: list[RevocationEvent]) -> list[LedgerCheckpoint]:
        return [LedgerCheckpoint(0, genesis), *(event.checkpoint for event in events)]

    def _read_verified(self) -> tuple[str, list[RevocationEvent]]:
        """Checks the schema, the store id, the genesis and every link. Runs inside the caller's transaction."""
        try:
            objects = set(self._conn.execute("SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"))
            meta = self._conn.execute("SELECT schema_version, store_id, genesis_digest, initialized_at_ms"
                                      " FROM wtn_meta").fetchall() if objects == _WITNESS_OBJECTS else []
            rows = self._conn.execute("SELECT sequence, event_type, consent_id, revoked_at_ms, previous_digest,"
                                      " digest FROM wtn_events ORDER BY sequence").fetchall() if meta else []
        except sqlite3.DatabaseError:
            raise WitnessError("file is not a readable revocation witness") from None
        if len(meta) != 1 or meta[0][:2] != (WITNESS_SCHEMA_VERSION, self._store_id):
            raise WitnessError("file is not an initialized revocation witness for this store id")
        _, _, genesis, initialized_at_ms = meta[0]
        if not _is_ms(initialized_at_ms) or genesis != _genesis_digest(self._store_id, initialized_at_ms):
            raise WitnessError("witness genesis is malformed")
        events: list[RevocationEvent] = []
        previous = genesis
        for expected_sequence, (sequence, event_type, consent_id, revoked_at_ms, previous_digest, digest) in (
            enumerate(rows, start=1)
        ):
            well_formed = (
                sequence == expected_sequence and event_type == EVENT_CONSENT_REVOKED
                and isinstance(consent_id, str) and _CONSENT_ID.fullmatch(consent_id) is not None
                and _is_ms(revoked_at_ms) and previous_digest == previous
                and digest == _event_digest(self._store_id, sequence, consent_id, revoked_at_ms, previous_digest)
            )
            if not well_formed:
                raise WitnessError("witness event chain is malformed")
            events.append(RevocationEvent(sequence, consent_id, revoked_at_ms, previous_digest, digest))
            previous = digest
        return genesis, events


# --- the controlled fixture transaction on the data file and the test entry point --------------------------------

def _connect_store(store_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{Path(store_path).resolve().as_uri()}?mode=rw", uri=True, isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _applied(conn: sqlite3.Connection) -> LedgerCheckpoint:
    rows = conn.execute("SELECT sequence, digest FROM vrs_applied_checkpoint LIMIT 2").fetchall()
    if len(rows) != 1:
        raise ReplayRefused("data file has no single applied checkpoint")
    return LedgerCheckpoint(*rows[0])


def _continue() -> None:
    pass


def apply_revocation(
    store_path: Path, event: RevocationEvent, *, before_commit: Callable[[], None] = _continue
) -> bool:
    """CONTROLLED TEST FIXTURE: the library does not apply stops, so this writes the store's tables directly.

    Applies ``event`` only directly after its predecessor. Tombstones, the consent revocation, envelope deletion and
    the applied checkpoint commit together. Returns False without changes if exactly this event is already applied;
    refuses anything else. An exception before COMMIT closes the connection and SQLite discards the transaction.
    """
    with closing(_connect_store(store_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        applied = _applied(conn)
        if applied == event.checkpoint:
            conn.execute("COMMIT")
            return False
        if applied != LedgerCheckpoint(event.sequence - 1, event.previous_digest):
            conn.execute("ROLLBACK")
            raise ReplayRefused("event does not directly follow the applied checkpoint")
        conn.execute("INSERT INTO vrs_tombstones SELECT reference_id, ?, ? FROM vrs_references WHERE consent_id = ?"
                     " AND reference_id NOT IN (SELECT reference_id FROM vrs_tombstones)",
                     (EVENT_CONSENT_REVOKED, event.revoked_at_ms, event.consent_id))
        conn.execute("UPDATE vrs_consents SET revoked_at_ms = ? WHERE consent_id = ? AND revoked_at_ms IS NULL",
                     (event.revoked_at_ms, event.consent_id))
        conn.execute(f"DELETE FROM {ENVELOPE_TABLE} WHERE reference_id IN"
                     " (SELECT reference_id FROM vrs_references WHERE consent_id = ?)", (event.consent_id,))
        conn.execute("UPDATE vrs_applied_checkpoint SET sequence = ?, digest = ?", (event.sequence, event.digest))
        before_commit()
        conn.execute("COMMIT")
    return True


def revoke_consent(
    witness: SqliteRevocationWitness, store_path: Path, consent_id: str, *,
    after_witness_commit: Callable[[], None] = _continue, before_local_commit: Callable[[], None] = _continue,
) -> RevocationEvent:
    """Test entry point: commit the event to the witness, then apply it to the data file in one transaction."""
    event = witness.append_revocation(consent_id)
    after_witness_commit()
    apply_revocation(store_path, event, before_commit=before_local_commit)
    return event


def replay_revocations(witness: SqliteRevocationWitness, store_path: Path) -> int:
    """Applies the witness events the data file lacks, in order. Never adopts a checkpoint the witness lacks."""
    checkpoints, events = witness.history()
    with closing(_connect_store(store_path)) as conn:
        applied = _applied(conn)
    if applied.sequence >= len(checkpoints) or applied != checkpoints[applied.sequence]:
        raise ReplayRefused("applied checkpoint is not on the witness chain")
    pending = events[applied.sequence:]
    for event in pending:
        apply_revocation(store_path, event)
    return len(pending)


# --- fixtures and helpers ----------------------------------------------------------------------------------------

@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    return tmp_path / "testonly-voice-reference-store.sqlite3"


@pytest.fixture
def witness_path(tmp_path: Path) -> Path:
    return tmp_path / "testonly-revocation-witness.sqlite3"


@pytest.fixture
def witness(store_path: Path, witness_path: Path, clock: FakeClock) -> Iterator[SqliteRevocationWitness]:
    """A witness at its genesis and a real encrypted store holding REF_1 under CONSENT."""
    initialize_witness(witness_path, store_id=STORE_ID, store_path=store_path, clock_ms=clock)
    opened = open_witness(witness_path, store_id=STORE_ID, store_path=store_path, clock_ms=clock)
    initialize_reference_store(store_path, store_id=STORE_ID, trusted_source=opened, clock_ms=clock)
    _raw(store_path, "INSERT INTO vrs_consents VALUES (?, ?, ?, ?, NULL)",
         (CONSENT, PERSON, f"{PURPOSE_RETAIN_REFERENCE},{PURPOSE_SUGGEST_FOR_HUMAN_REVIEW}", CONSENT_EXPIRES_MS))
    _retain(store_path, opened, clock, TEST_ONLY_KEY)
    clock.now_ms += 1_000  # later events get a distinct injected time
    yield opened
    opened.close()


def _reopen(witness_path: Path, store_path: Path, clock: FakeClock) -> SqliteRevocationWitness:
    """A restart: a new connection that sees only what the witness file committed."""
    return open_witness(witness_path, store_id=STORE_ID, store_path=store_path, clock_ms=clock)


def _match(store_path: Path, source, clock: FakeClock, monkeypatch):
    return _traced_open(store_path, source, clock, TEST_ONLY_KEY, monkeypatch)


def _copy_db(source: Path, destination: Path) -> None:
    with closing(sqlite3.connect(source)) as src, closing(sqlite3.connect(destination)) as dst:
        src.backup(dst)


def _data_state(path: Path) -> tuple:
    return (_raw(path, "SELECT sequence, digest FROM vrs_applied_checkpoint"),
            _raw(path, "SELECT reference_id, reason, ended_at_ms FROM vrs_tombstones ORDER BY reference_id"),
            _raw(path, "SELECT consent_id, revoked_at_ms FROM vrs_consents ORDER BY consent_id"),
            _row_counts(path))


def _revoked_state(event: RevocationEvent) -> tuple:
    return ([(event.sequence, event.digest)], [(REF_1, EVENT_CONSENT_REVOKED, event.revoked_at_ms)],
            [(CONSENT, event.revoked_at_ms)], (1, 0))


def _stop() -> None:
    raise SimulatedProcessStop


# --- the witness commits first, then one local transaction -------------------------------------------------------

def test_revocation_commits_to_the_witness_then_applies_locally_together(witness, store_path, clock, monkeypatch):
    event = revoke_consent(witness, store_path, CONSENT)

    assert (event.sequence, event.consent_id, event.revoked_at_ms) == (1, CONSENT, clock.now_ms)
    assert _data_state(store_path) == _revoked_state(event)
    _assert_denied_without_envelope_access(_match(store_path, witness, clock, monkeypatch), "reference_ended")


def test_committed_event_survives_reopen_and_its_digest_is_reproducible(witness, witness_path, store_path, clock,
                                                                        tmp_path):
    event = revoke_consent(witness, store_path, CONSENT)
    witness.close()

    with _reopen(witness_path, store_path, clock) as reopened:
        assert reopened.history()[1] == [event]
        assert reopened.read_stamp(STORE_ID) == TrustedCheckpointStamp(STORE_ID, event.checkpoint, clock.now_ms)
    # Same store id, injected times and event: an independent file reproduces both digests (stable, not secret).
    other_path = tmp_path / "testonly-second-witness.sqlite3"
    clock.now_ms = NOW_MS
    initialize_witness(other_path, store_id=STORE_ID, store_path=store_path, clock_ms=clock)
    with _reopen(other_path, store_path, clock) as other:
        clock.now_ms = event.revoked_at_ms
        assert other.append_revocation(CONSENT) == event


# --- crash, restart, replay ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("crash_point", ["after_witness_commit", "before_local_commit"])
def test_crash_after_the_witness_commit_fails_closed_until_replay_converges(
    witness, witness_path, store_path, clock, monkeypatch, crash_point
):
    before = _data_state(store_path)
    with pytest.raises(SimulatedProcessStop):
        revoke_consent(witness, store_path, CONSENT, **{crash_point: _stop})
    witness.close()  # the "process" ends
    assert _data_state(store_path) == before  # the local transaction never committed

    with _reopen(witness_path, store_path, clock) as restarted:
        (event,) = restarted.history()[1]
        _assert_denied_without_envelope_access(_match(store_path, restarted, clock, monkeypatch),
                                               "store_behind_authority")

        assert replay_revocations(restarted, store_path) == 1
        assert _data_state(store_path) == _revoked_state(event)
        assert replay_revocations(restarted, store_path) == 0  # idempotent
        assert _data_state(store_path) == _revoked_state(event)
        _assert_denied_without_envelope_access(_match(store_path, restarted, clock, monkeypatch), "reference_ended")
        with _open(store_path, restarted, clock) as fresh_store:
            refused = fresh_store.retain(binding(REF_2, "rec_" + "a2" * 16), PAYLOAD, key=TEST_ONLY_KEY,
                                         key_id=KEY_ID)
        assert refused.code == "reuse_consent_revoked"


def test_old_data_file_restored_alone_still_refuses(witness, store_path, clock, monkeypatch, tmp_path):
    data_backup = tmp_path / "testonly-store-backup.sqlite3"
    _copy_db(store_path, data_backup)
    event = revoke_consent(witness, store_path, CONSENT)

    _copy_db(data_backup, store_path)

    assert _row_counts(store_path) == (1, 1)  # the restored file holds the old envelope again ...
    _assert_denied_without_envelope_access(_match(store_path, witness, clock, monkeypatch), "store_behind_authority")
    assert replay_revocations(witness, store_path) == 1  # ... until the committed event is replayed onto it
    assert _data_state(store_path) == _revoked_state(event)


# --- replay refuses instead of inventing authority ----------------------------------------------------------------

def test_replay_refuses_a_local_checkpoint_that_is_not_on_the_chain(witness, store_path):
    witness.append_revocation(CONSENT)
    _raw(store_path, "UPDATE vrs_applied_checkpoint SET digest = ?", ("f" * 64,))
    before = _data_state(store_path)

    with pytest.raises(ReplayRefused):
        replay_revocations(witness, store_path)

    assert _data_state(store_path) == before


def test_apply_refuses_a_missing_predecessor_or_a_different_event(witness, store_path):
    first = witness.append_revocation(CONSENT)
    second = witness.append_revocation(OTHER_CONSENT)
    before = _data_state(store_path)

    with pytest.raises(ReplayRefused):
        apply_revocation(store_path, second)  # its predecessor is not applied
    assert _data_state(store_path) == before

    assert apply_revocation(store_path, first) and apply_revocation(store_path, second)
    assert not apply_revocation(store_path, second)  # exactly this event again: no change
    with pytest.raises(ReplayRefused):
        apply_revocation(store_path, first)  # an older event is never re-applied out of order
    with pytest.raises(ReplayRefused):
        apply_revocation(store_path, replace(second, consent_id=CONSENT, digest="e" * 64))


def test_data_file_ahead_of_a_restored_witness_is_refused(witness, witness_path, store_path, clock, monkeypatch,
                                                          tmp_path):
    witness_backup = tmp_path / "testonly-witness-backup.sqlite3"
    _copy_db(witness_path, witness_backup)
    revoke_consent(witness, store_path, CONSENT)
    witness.close()

    _copy_db(witness_backup, witness_path)

    with _reopen(witness_path, store_path, clock) as restored:
        _assert_denied_without_envelope_access(_match(store_path, restored, clock, monkeypatch), "checkpoint_mismatch")
        with pytest.raises(ReplayRefused):
            replay_revocations(restored, store_path)
        assert restored.history()[1] == []  # the witness does not adopt the newer local checkpoint


# --- explicit initialization; open never creates, repairs or issues a genesis -----------------------------------

def _missing(path: Path, store_path: Path, clock: FakeClock) -> None:
    pass


def _foreign(path: Path, store_path: Path, clock: FakeClock) -> None:
    _raw(path, "CREATE TABLE recordings (id TEXT)")


def _not_sqlite(path: Path, store_path: Path, clock: FakeClock) -> None:
    path.write_bytes(b"TEST-ONLY-NOT-A-DATABASE")


def _other_store(path: Path, store_path: Path, clock: FakeClock) -> None:
    initialize_witness(path, store_id=OTHER_STORE_ID, store_path=store_path, clock_ms=clock)


def _broken_link(path: Path, store_path: Path, clock: FakeClock) -> None:
    initialize_witness(path, store_id=STORE_ID, store_path=store_path, clock_ms=clock)
    _raw(path, "INSERT INTO wtn_events VALUES (1, 'consent_revoked', ?, ?, ?, ?)",
         (CONSENT, NOW_MS, "0" * 64, "0" * 64))  # the previous digest is not the genesis


def _dropped_trigger(path: Path, store_path: Path, clock: FakeClock) -> None:
    initialize_witness(path, store_id=STORE_ID, store_path=store_path, clock_ms=clock)
    _raw(path, "DROP TRIGGER wtn_events_no_delete")


@pytest.mark.parametrize("prepare", [_missing, _foreign, _not_sqlite, _other_store, _broken_link, _dropped_trigger],
                         ids=["missing", "foreign", "not-sqlite", "other-store", "broken-link", "dropped-trigger"])
def test_unusable_witness_is_refused_and_left_as_is(witness_path, store_path, clock, prepare):
    prepare(witness_path, store_path, clock)
    before = witness_path.read_bytes() if witness_path.exists() else None

    with pytest.raises(WitnessError):
        _reopen(witness_path, store_path, clock)

    assert (witness_path.read_bytes() if witness_path.exists() else None) == before


def test_initialization_is_explicit_and_needs_a_distinct_new_file(witness, witness_path, store_path, clock, tmp_path):
    before = witness_path.read_bytes()
    with pytest.raises(WitnessError):
        initialize_witness(witness_path, store_id=STORE_ID, store_path=store_path, clock_ms=clock)
    assert witness_path.read_bytes() == before

    data_before = store_path.read_bytes()
    alias = tmp_path / "testonly-alias.sqlite3"
    alias.symlink_to(store_path)
    for same_file in (store_path, alias):
        with pytest.raises(WitnessError):
            initialize_witness(same_file, store_id=STORE_ID, store_path=store_path, clock_ms=clock)
        with pytest.raises(WitnessError):
            open_witness(same_file, store_id=STORE_ID, store_path=store_path, clock_ms=clock)
    assert store_path.read_bytes() == data_before
    with pytest.raises(WitnessError):
        witness.read_stamp(OTHER_STORE_ID)


def test_committed_events_cannot_be_updated_or_deleted(witness, witness_path):
    event = witness.append_revocation(CONSENT)

    for statement in ("UPDATE wtn_events SET consent_id = consent_id", "DELETE FROM wtn_events"):
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            _raw(witness_path, statement)

    assert witness.history()[1] == [event]


# --- boundary -----------------------------------------------------------------------------------------------------

def test_boundary_restoring_both_old_files_together_is_not_detected(witness, witness_path, store_path, clock,
                                                                   monkeypatch, tmp_path):
    data_backup = tmp_path / "testonly-store-backup.sqlite3"
    witness_backup = tmp_path / "testonly-witness-backup.sqlite3"
    _copy_db(store_path, data_backup)
    _copy_db(witness_path, witness_backup)
    revoke_consent(witness, store_path, CONSENT)
    witness.close()

    _copy_db(data_backup, store_path)
    _copy_db(witness_backup, witness_path)

    with _reopen(witness_path, store_path, clock) as restored:
        result, selected_envelope, decrypted = _match(store_path, restored, clock, monkeypatch)
    # BOUNDARY: the restored pair agrees with itself, so the dummy payload opens again. This same-host fixture
    # cannot attest monotonicity; detecting this needs an authority outside everything restored together.
    assert (result.decision.allowed, result.payload, selected_envelope, decrypted) == (True, PAYLOAD, True, True)
