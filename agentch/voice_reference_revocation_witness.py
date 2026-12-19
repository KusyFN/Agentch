"""Local revocation checkpoint witness for the encrypted voice reference store (Issue #66, library only).

Nothing in the worker, API, MCP server or scheduler imports this module; only the default-off operator pilot
(``agentch voice-reference-pilot``, agentch/voice_reference_pilot.py) does. It adds no setting, route, default,
dependency, key or schedule, and it never touches the main Agentch database or any recording archive.

What it is
----------
One SQLite file, :data:`WITNESS_FILENAME`, in a directory the caller names explicitly. The directory must be a real
directory (not a symbolic link) owned by the current user, not writable by group or others, and disjoint from the
reference store's directory: neither may contain the other. The file holds the store id, a random witness nonce
and an append-only chain of published stops for whole consents or individual references. A separate
append-only set of enrollment reservations prevents reuse of an intent lost from an older store backup.

* :func:`initialize_revocation_witness` creates the file once. :func:`open_revocation_witness` opens it read-write,
  never creates or repairs it, and verifies the schema, the store id and the whole chain.
* :meth:`RevocationWitness.publish_consent_revocation` appends one stop after an expected head (compare and append).
  A retry with the same stop id and consent returns the committed stop. Any other reuse of a stop id or consent is a
  :class:`StopConflict`. A moved head is a :class:`StaleWitnessHead`.
* :meth:`RevocationWitness.read_stamp` makes the witness the store's ``TrustedCheckpointSource``.
* :func:`replay_stops` applies, in chain order and in bounded batches, the stops a reference store lacks.

Trust and backup domain
-----------------------
The witness is authoritative only while it is never rolled back. Its directory must be a separate backup domain:
excluded from every backup or snapshot that can restore the reference store or a recording archive, and never
restored over a newer witness. A restored store or archive is then detected (``store_behind_authority``) and replay
re-applies every stop. If the witness and the store are restored together to an older pair, nothing here detects it.

The digest chain detects damaged, reordered or replaced rows. It is NOT authentication: anyone who can write the
file can recompute every digest. The operator must trust every account that can write the witness directory.

Durability and locking: rollback journal (WAL refused), ``synchronous = FULL``, one short transaction per operation,
writers serialized by SQLite's ``BEGIN IMMEDIATE`` lock with a bounded busy timeout. Not thread-safe; one handle per
thread. POSIX only (ownership and mode checks).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from agentch.voice_reference_eligibility import (
    CONSENT_ID_PATTERN,
    PROPOSED_MAX_REFERENCES_TOTAL,
    REFERENCE_ID_PATTERN,
    EndedReason,
    LedgerCheckpoint,
    ReferenceBinding,
    _check_reference,
    _checkpoint_is_well_formed,
    _is_ms,
)
from agentch.voice_reference_store import (
    REFERENCE_END_REASONS,
    STORE_ID_PATTERN,
    ConsentRevocationStop,
    ReferenceEndStop,
    ReferenceStore,
    TrustedCheckpointStamp,
)

WITNESS_FILENAME = "voice-reference-revocation-witness.sqlite3"
WITNESS_SCHEMA_VERSION = 1
STOP_ID_PATTERN = r"^vst_[0-9a-f]{32}$"
STOP_KIND_CONSENT_REVOKED = "consent_revoked"
STOP_KIND_REFERENCE_ENDED = "reference_ended"
# Proposed bounds, not decided for production: total stops one witness accepts, and stops one read returns.
MAX_WITNESS_STOPS = 100_000
MAX_ENROLLMENT_RESERVATIONS = 100_000
MAX_STOPS_PER_READ = 1_000
DEFAULT_BUSY_TIMEOUT_MS = 5_000
MAX_BUSY_TIMEOUT_MS = 60_000

_DIGEST_DOMAIN = "agentch.voice-reference-revocation-witness.v1"
_STORE_ID = re.compile(STORE_ID_PATTERN)
_STOP_ID = re.compile(STOP_ID_PATTERN)
_CONSENT_ID = re.compile(CONSENT_ID_PATTERN)
_REFERENCE_ID = re.compile(REFERENCE_ID_PATTERN)
_NONCE = re.compile(r"^[0-9a-f]{32}$")
_STOP_COLUMNS = "sequence, stop_id, kind, consent_id, published_at_ms, previous_digest, digest"

# (type, name, exact CREATE statement). open compares sqlite_master with this set, so a dropped or rewritten
# trigger, an extra table or a changed column is refused.
_SCHEMA_OBJECTS = (
    ("table", "wtn_meta",
     "CREATE TABLE wtn_meta (singleton INTEGER PRIMARY KEY CHECK (singleton = 1), schema_version INTEGER NOT NULL,"
     " store_id TEXT NOT NULL, witness_nonce TEXT NOT NULL, initialized_at_ms INTEGER NOT NULL,"
     " genesis_digest TEXT NOT NULL)"),
    ("table", "wtn_stops",
     "CREATE TABLE wtn_stops (sequence INTEGER PRIMARY KEY CHECK (sequence >= 1), stop_id TEXT NOT NULL UNIQUE,"
     " kind TEXT NOT NULL CHECK (kind = 'consent_revoked'), consent_id TEXT NOT NULL UNIQUE,"
     " published_at_ms INTEGER NOT NULL, previous_digest TEXT NOT NULL, digest TEXT NOT NULL UNIQUE)"),
    ("trigger", "wtn_meta_no_update",
     "CREATE TRIGGER wtn_meta_no_update BEFORE UPDATE ON wtn_meta"
     " BEGIN SELECT RAISE(ABORT, 'witness identity is immutable'); END"),
    ("trigger", "wtn_meta_no_delete",
     "CREATE TRIGGER wtn_meta_no_delete BEFORE DELETE ON wtn_meta"
     " BEGIN SELECT RAISE(ABORT, 'witness identity is immutable'); END"),
    ("trigger", "wtn_stops_no_update",
     "CREATE TRIGGER wtn_stops_no_update BEFORE UPDATE ON wtn_stops"
     " BEGIN SELECT RAISE(ABORT, 'witness stops are append-only'); END"),
    ("trigger", "wtn_stops_no_delete",
     "CREATE TRIGGER wtn_stops_no_delete BEFORE DELETE ON wtn_stops"
     " BEGIN SELECT RAISE(ABORT, 'witness stops are append-only'); END"),
)
_EXPECTED_OBJECTS = frozenset(_SCHEMA_OBJECTS)

# The first explicit reference end extends the original schema in the same transaction as publication.
# Legacy readers reject extra objects. The original consent rows and genesis retain their exact format.
_END_OBJECTS = (
    ("table", "wtn_reference_ends",
     "CREATE TABLE wtn_reference_ends (sequence INTEGER PRIMARY KEY CHECK (sequence >= 1),"
     " reference_id TEXT NOT NULL UNIQUE, reason TEXT NOT NULL, published_at_ms INTEGER NOT NULL,"
     " previous_digest TEXT NOT NULL, digest TEXT NOT NULL UNIQUE)"),
    ("trigger", "wtn_reference_ends_no_update",
     "CREATE TRIGGER wtn_reference_ends_no_update BEFORE UPDATE ON wtn_reference_ends"
     " BEGIN SELECT RAISE(ABORT, 'witness stops are append-only'); END"),
    ("trigger", "wtn_reference_ends_no_delete",
     "CREATE TRIGGER wtn_reference_ends_no_delete BEFORE DELETE ON wtn_reference_ends"
     " BEGIN SELECT RAISE(ABORT, 'witness stops are append-only'); END"),
    ("trigger", "wtn_reference_ends_unique_sequence",
     "CREATE TRIGGER wtn_reference_ends_unique_sequence BEFORE INSERT ON wtn_reference_ends"
     " WHEN EXISTS (SELECT 1 FROM wtn_stops WHERE sequence = NEW.sequence)"
     " BEGIN SELECT RAISE(ABORT, 'duplicate witness sequence'); END"),
    ("trigger", "wtn_stops_unique_sequence",
     "CREATE TRIGGER wtn_stops_unique_sequence BEFORE INSERT ON wtn_stops"
     " WHEN EXISTS (SELECT 1 FROM wtn_reference_ends WHERE sequence = NEW.sequence)"
     " BEGIN SELECT RAISE(ABORT, 'duplicate witness sequence'); END"),
)
_EXTENDED_OBJECTS = _EXPECTED_OBJECTS | frozenset(_END_OBJECTS)
_CONSENT_JOURNAL = f"SELECT {_STOP_COLUMNS}, NULL AS reference_id, NULL AS reason FROM wtn_stops"
_MIXED_JOURNAL = (
    _CONSENT_JOURNAL
    + " UNION ALL SELECT sequence, NULL, 'reference_ended', NULL, published_at_ms, previous_digest, digest,"
    " reference_id, reason FROM wtn_reference_ends"
)

# Reservations do not consume stop sequence numbers or modify the store's applied checkpoint.
# No plaintext identifier, voice feature or audio is required to check a repeated binding.
_RESERVATION_OBJECTS = (
    ("table", "wtn_reservations",
     "CREATE TABLE wtn_reservations (position INTEGER PRIMARY KEY CHECK (position >= 1),"
     " intent_tag TEXT NOT NULL UNIQUE, reference_tag TEXT NOT NULL UNIQUE,"
     " binding_tag TEXT NOT NULL, digest TEXT NOT NULL UNIQUE)"),
    ("trigger", "wtn_reservations_no_update",
     "CREATE TRIGGER wtn_reservations_no_update BEFORE UPDATE ON wtn_reservations"
     " BEGIN SELECT RAISE(ABORT, 'enrollment reservations are append-only'); END"),
    ("trigger", "wtn_reservations_no_delete",
     "CREATE TRIGGER wtn_reservations_no_delete BEFORE DELETE ON wtn_reservations"
     " BEGIN SELECT RAISE(ABORT, 'enrollment reservations are append-only'); END"),
)
_RESERVATION_SCHEMA = frozenset(_RESERVATION_OBJECTS)
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


class WitnessError(RuntimeError):
    """The witness is missing, foreign, malformed, locked, moved backwards or refused the call. Fixed messages."""


class StaleWitnessHead(WitnessError):
    """The caller's expected head is not the current head. Nothing was written; ``head`` is the current head."""

    def __init__(self, head: LedgerCheckpoint) -> None:
        super().__init__("expected head is not the current witness head")
        self.head = head


class StopConflict(WitnessError):
    """The stop id or the consent is already used by a different committed stop, which is ``existing``."""

    def __init__(self, message: str, existing: StopRecord) -> None:
        super().__init__(message)
        self.existing = existing


class WitnessClockError(WitnessError):
    """The injected clock failed, returned a non-time, or is earlier than the latest published stop."""


class ReplayRefused(WitnessError):
    """The store's applied checkpoint is not on this witness chain, or is ahead of it. Nothing was applied."""


@dataclass(frozen=True)
class StopRecord:
    """One committed stop. ``digest`` names the chain state after it; integrity only, not authentication."""

    sequence: int
    stop_id: str
    kind: str
    consent_id: str
    published_at_ms: int   # the witness clock at publication; never earlier than the previous stop
    previous_digest: str   # the genesis digest for sequence 1
    digest: str

    @property
    def checkpoint(self) -> LedgerCheckpoint:
        return LedgerCheckpoint(self.sequence, self.digest)

    @property
    def previous_checkpoint(self) -> LedgerCheckpoint:
        return LedgerCheckpoint(self.sequence - 1, self.previous_digest)

    def store_stop(self) -> ConsentRevocationStop:
        return ConsentRevocationStop(self.consent_id, self.published_at_ms, self.previous_checkpoint, self.checkpoint)


@dataclass(frozen=True)
class ReplayResult:
    applied: int        # stops applied by this call
    caught_up: bool     # the store reached the witness head read at the start of this call


@dataclass(frozen=True)
class _ChainPoint:
    sequence: int
    digest: str
    published_at_ms: int  # the genesis uses the initialization time


def initialize_revocation_witness(
    witness_dir: Path, *, store_id: str, store_path: Path, clock_ms: Callable[[], int]
) -> None:
    """Creates the witness file in ``witness_dir``, once. Refuses an existing file; leaves nothing on failure.

    Initialize the witness before the reference store, and pass the opened witness as the store's trusted source.
    """
    _check_store_id(store_id)
    path = _witness_file(witness_dir, store_path)
    initialized_at_ms = _read_clock(clock_ms)
    nonce = os.urandom(16).hex()  # a re-initialized witness never reproduces an earlier genesis
    try:
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600))
    except FileExistsError:
        raise WitnessError("a witness already exists in this directory; it is initialized only once") from None
    try:
        conn = _connect(path, DEFAULT_BUSY_TIMEOUT_MS)
        try:
            conn.execute("BEGIN IMMEDIATE")
            for _, _, statement in _SCHEMA_OBJECTS:
                conn.execute(statement)
            conn.execute("INSERT INTO wtn_meta VALUES (1, ?, ?, ?, ?, ?)",
                         (WITNESS_SCHEMA_VERSION, store_id, nonce, initialized_at_ms,
                          _genesis_digest(store_id, nonce, initialized_at_ms)))
            conn.execute("COMMIT")
        finally:
            conn.close()
        _fsync_directory(path.parent)  # the new directory entry survives a power loss
    except BaseException:
        for leftover in (path, path.with_name(path.name + "-journal")):  # created by this call; nothing committed
            leftover.unlink(missing_ok=True)
        raise


def open_revocation_witness(
    witness_dir: Path, *, store_id: str, store_path: Path, clock_ms: Callable[[], int],
    busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
) -> RevocationWitness:
    """Opens an initialized witness after verifying its schema, store id and whole chain. Close with ``close()``."""
    _check_store_id(store_id)
    if not _is_ms(busy_timeout_ms) or busy_timeout_ms > MAX_BUSY_TIMEOUT_MS:
        raise ValueError(f"busy_timeout_ms must be an integer in [0, {MAX_BUSY_TIMEOUT_MS}]")
    witness = RevocationWitness(_connect(_witness_file(witness_dir, store_path), busy_timeout_ms), store_id, clock_ms)
    try:
        witness.head()
    except BaseException:
        witness.close()
        raise
    return witness


class RevocationWitness:
    """One connection to one witness file. Every operation re-verifies the chain from the last verified head."""

    def __init__(self, conn: sqlite3.Connection, store_id: str, clock_ms: Callable[[], int]) -> None:
        self._conn = conn
        self._store_id = store_id
        self._clock_ms = clock_ms
        self._meta: tuple | None = None          # the identity row seen at open; must never change
        self._verified: _ChainPoint | None = None  # the newest head this handle has verified
        self._journal = _CONSENT_JOURNAL  # selected anew from the exact schema inside each transaction
        self._reservation_head: tuple[int, str] | None = None

    @property
    def store_id(self) -> str:
        return self._store_id

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> RevocationWitness:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # --- reads --------------------------------------------------------------------------------------------------

    def head(self) -> LedgerCheckpoint:
        with self._transaction("BEGIN DEFERRED"):
            point = self._verify()
        return LedgerCheckpoint(point.sequence, point.digest)

    def read_stamp(self, store_id: str) -> TrustedCheckpointStamp:
        """``TrustedCheckpointSource``: the verified head, stamped with the injected clock."""
        if store_id != self._store_id:
            raise WitnessError("witness belongs to another store")
        with self._transaction("BEGIN DEFERRED"):
            point = self._verify()
            genesis = None
            if self._journal == _MIXED_JOURNAL:
                genesis = LedgerCheckpoint(0, self._point_at(0).digest)
        now_ms = _read_clock(self._clock_ms)
        if now_ms < point.published_at_ms:
            raise WitnessClockError("clock is earlier than the latest witness entry")
        return TrustedCheckpointStamp(self._store_id, LedgerCheckpoint(point.sequence, point.digest), now_ms, genesis)

    def checkpoint_at(self, sequence: int) -> LedgerCheckpoint:
        """The chain checkpoint at ``sequence`` (0 is the genesis). Raises ValueError beyond the head."""
        if not _is_ms(sequence):
            raise ValueError("sequence must be a non-negative integer")
        with self._transaction("BEGIN DEFERRED"):
            if sequence > self._verify().sequence:
                raise ValueError("sequence is beyond the witness head")
            point = self._point_at(sequence)
        return LedgerCheckpoint(point.sequence, point.digest)

    def list_stops(self, *, after_sequence: int, limit: int) -> tuple[StopRecord | ReferenceEndStop, ...]:
        """At most ``limit`` stops after ``after_sequence``, in chain order, from one verified read."""
        if not _is_ms(after_sequence):
            raise ValueError("after_sequence must be a non-negative integer")
        if not _is_ms(limit) or not 1 <= limit <= MAX_STOPS_PER_READ:
            raise ValueError(f"limit must be an integer in [1, {MAX_STOPS_PER_READ}]")
        with self._transaction("BEGIN DEFERRED"):
            if after_sequence > self._verify().sequence:
                raise ValueError("after_sequence is beyond the witness head")
            previous = self._point_at(after_sequence)
            rows = self._conn.execute(f"SELECT * FROM ({self._journal}) WHERE sequence > ?"
                                      " ORDER BY sequence LIMIT ?", (after_sequence, limit)).fetchall()
            records = []
            for row in rows:
                record = self._record(row, previous)
                records.append(record)
                previous = _ChainPoint(record.sequence, record.digest, record.published_at_ms)
        return tuple(records)

    def stop_for_consent(self, consent_id: str) -> StopRecord | None:
        """The committed stop for ``consent_id``, or None. Consent provisioning must refuse a stopped consent."""
        _check_consent_id(consent_id)
        with self._transaction("BEGIN DEFERRED"):
            self._verify()
            return self._find("consent_id", consent_id)

    # --- one-use derivation intents --------------------------------------------------------------------------------

    def enrollment_conflict(self, binding: ReferenceBinding) -> str | None:
        """Return a conflict code before derivation, or None for a new or identical binding."""
        _check_reference("binding", binding)
        with self._transaction("BEGIN DEFERRED"):
            self._verify()
            conflict, _ = self._reservation_status(self._reservation_tags(binding))
            return conflict

    def reserve_enrollment(self, binding: ReferenceBinding, *, expected_head: LedgerCheckpoint) -> str | None:
        """Bind an intent and reference permanently. Returns a conflict code or None on success or exact retry.

        Called under the enrollment writer's archive lock only after derivation and fresh authorization checks.
        The reservation survives a later failed store write. It never grants permission to retain a reference.
        """
        if not _checkpoint_is_well_formed(expected_head):
            raise ValueError("expected_head must be a well-formed LedgerCheckpoint")
        _check_reference("binding", binding)
        tags = self._reservation_tags(binding)
        with self._transaction("BEGIN IMMEDIATE"):
            head = self._verify()
            current = LedgerCheckpoint(head.sequence, head.digest)
            if current != expected_head:
                raise StaleWitnessHead(current)
            conflict, reserved = self._reservation_status(tags)
            if conflict or reserved:
                return conflict
            if self._reservation_head is None:
                for _, _, statement in _RESERVATION_OBJECTS:
                    self._conn.execute(statement)
                previous = (0, self._point_at(0).digest)
            else:
                previous = self._reservation_head
            position = previous[0] + 1
            if position > MAX_ENROLLMENT_RESERVATIONS:
                raise WitnessError("witness holds the maximum number of enrollment reservations")
            digest = _reservation_digest(position, tags, previous[1])
            self._conn.execute("INSERT INTO wtn_reservations VALUES (?, ?, ?, ?, ?)", (position, *tags, digest))
        self._reservation_head = position, digest
        return None

    def _reservation_tags(self, binding: ReferenceBinding) -> tuple[str, str, str]:
        def tag(kind: str, value: object) -> str:
            return _digest({"kind": kind, "store_id": self._store_id, "value": value})

        # Explicit fields keep the on-disk representation stable if the Python dataclass gains fields.
        metadata = {
            "version": 1, "intent": binding.source_intent_id, "reference": binding.reference_id,
            "person": binding.person_id, "consent": binding.consent_id, "recording": binding.source_recording_id,
            "deadline_ms": binding.audio_deadline_ms, "extractor": binding.extractor.namespace,
            "fingerprint": binding.extractor.fingerprint, "dimension": binding.extractor.dimension,
        }
        return tag("intent", binding.source_intent_id), tag("reference", binding.reference_id), tag("binding", metadata)

    def _reservation_status(self, tags: tuple[str, str, str]) -> tuple[str | None, bool]:
        if self._reservation_head is None:
            return None, False
        intent, reference, binding = tags
        row = self._conn.execute("SELECT intent_tag, binding_tag FROM wtn_reservations WHERE reference_tag = ?",
                                 (reference,)).fetchone()
        if row is not None:
            if row != (intent, binding):
                return "reference_id_conflict", False
            return None, True
        if self._conn.execute("SELECT 1 FROM wtn_reservations WHERE intent_tag = ?", (intent,)).fetchone():
            return "intent_already_used", False
        return None, False

    # --- publication ----------------------------------------------------------------------------------------------

    def publish_reference_ends(
        self, entries: tuple[tuple[str, EndedReason], ...], *, expected_head: LedgerCheckpoint, not_before_ms: int = 0
    ) -> tuple[ReferenceEndStop, ...]:
        """Permanently stop 1..500 distinct references together, in the caller's order.

        The operator first selects terminal references at or before ``not_before_ms``. A stale plan or an id
        already stopped individually aborts the entire publication. After a lost answer, replay and
        select again from the remaining live references. A consent revocation always uses its own API.
        """
        if not _checkpoint_is_well_formed(expected_head):
            raise ValueError("expected_head must be a well-formed LedgerCheckpoint")
        if not _is_ms(not_before_ms):
            raise ValueError("not_before_ms must be a non-negative integer")
        if not isinstance(entries, tuple) or not 1 <= len(entries) <= PROPOSED_MAX_REFERENCES_TOTAL:
            raise ValueError("invalid number of reference ends")
        seen = set()
        for entry in entries:
            if not (isinstance(entry, tuple) and len(entry) == 2
                    and isinstance(entry[0], str) and _REFERENCE_ID.fullmatch(entry[0])
                    and isinstance(entry[1], str) and entry[1] in REFERENCE_END_REASONS
                    and entry[0] not in seen):
                raise ValueError("invalid or repeated reference end")
            seen.add(entry[0])
        records = []
        with self._transaction("BEGIN IMMEDIATE"):
            head = self._verify()
            published_at_ms = self._publication_time(head, expected_head, len(entries))
            if published_at_ms < not_before_ms:
                raise WitnessClockError("witness clock moved backwards after selection")
            if self._journal == _CONSENT_JOURNAL:
                for _, _, statement in _END_OBJECTS:
                    self._conn.execute(statement)
            previous = expected_head
            for reference_id, reason in entries:
                sequence = previous.sequence + 1
                digest = _end_digest(self._store_id, sequence, reference_id, reason, published_at_ms, previous.digest)
                checkpoint = LedgerCheckpoint(sequence, digest)
                try:
                    self._conn.execute("INSERT INTO wtn_reference_ends VALUES (?, ?, ?, ?, ?, ?)",
                                       (sequence, reference_id, reason, published_at_ms, previous.digest, digest))
                except sqlite3.IntegrityError as exc:
                    raise WitnessError("reference end conflicts with the witness") from exc
                records.append(ReferenceEndStop(reference_id, reason, published_at_ms, previous, checkpoint))
                previous = checkpoint
        self._journal = _MIXED_JOURNAL
        self._verified = _ChainPoint(previous.sequence, previous.digest, published_at_ms)
        return tuple(records)

    def publish_consent_revocation(
        self, *, stop_id: str, consent_id: str, expected_head: LedgerCheckpoint
    ) -> StopRecord:
        """Commits one ``consent_revoked`` stop directly after ``expected_head``, durably, before returning.

        A retry with the same ``stop_id`` and ``consent_id`` returns the committed stop, whatever ``expected_head``
        is, so a caller that lost the answer can safely retry. Raises StopConflict if the stop id names another
        consent or the consent was stopped under another stop id, StaleWitnessHead if the head moved, and
        WitnessClockError if the clock is earlier than the head. Nothing is written in any of those cases.
        """
        if not isinstance(stop_id, str) or not _STOP_ID.fullmatch(stop_id):
            raise ValueError(f"stop_id must match {STOP_ID_PATTERN}")
        _check_consent_id(consent_id)
        if not _checkpoint_is_well_formed(expected_head):
            raise ValueError("expected_head must be a well-formed LedgerCheckpoint")
        with self._transaction("BEGIN IMMEDIATE"):
            head = self._verify()
            existing = self._find("stop_id", stop_id)
            if existing is not None:
                if existing.consent_id == consent_id:
                    return existing  # duplicate retry: nothing new to write
                raise StopConflict("stop id is already published for another consent", existing)
            existing = self._find("consent_id", consent_id)
            if existing is not None:
                raise StopConflict("consent is already stopped under another stop id", existing)
            published_at_ms = self._publication_time(head, expected_head, 1)
            sequence = head.sequence + 1
            record = StopRecord(sequence, stop_id, STOP_KIND_CONSENT_REVOKED, consent_id, published_at_ms,
                                head.digest, _stop_digest(self._store_id, sequence, stop_id, consent_id,
                                                          published_at_ms, head.digest))
            self._conn.execute(f"INSERT INTO wtn_stops ({_STOP_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?)",
                               (record.sequence, record.stop_id, record.kind, record.consent_id,
                                record.published_at_ms, record.previous_digest, record.digest))
        # Only after COMMIT returned: the next verification starts from the new head.
        self._verified = _ChainPoint(record.sequence, record.digest, record.published_at_ms)
        return record

    def _publication_time(self, head: _ChainPoint, expected_head: LedgerCheckpoint, count: int) -> int:
        current = LedgerCheckpoint(head.sequence, head.digest)
        if expected_head != current:
            raise StaleWitnessHead(current)
        if head.sequence + count > MAX_WITNESS_STOPS:
            raise WitnessError("witness holds the maximum number of stops")
        published_at_ms = _read_clock(self._clock_ms)
        if published_at_ms < head.published_at_ms:
            raise WitnessClockError("clock is earlier than the latest witness entry")
        return published_at_ms

    # --- verification; every helper below runs inside the caller's transaction -----------------------------------

    @contextmanager
    def _transaction(self, begin: str) -> Iterator[None]:
        """One explicit transaction. Rolls back on any exception and maps SQLite errors to WitnessError."""
        try:
            self._conn.execute(begin)
            try:
                yield
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")
        except sqlite3.OperationalError as exc:  # locked, busy or I/O; malformed files raise DatabaseError
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise WitnessError("witness is locked or unavailable") from exc
        except sqlite3.DatabaseError as exc:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise WitnessError("file is not a readable revocation witness") from exc

    def _verify(self) -> _ChainPoint:
        """Checks schema and identity, then every stop after the last verified head; returns the current head.

        Refuses a head older than one this handle already verified: the file was restored or replaced while open.
        """
        objects = set(self._conn.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall())
        reservations = _RESERVATION_SCHEMA <= objects
        if reservations:
            objects -= _RESERVATION_SCHEMA
        elif self._reservation_head is not None:
            raise WitnessError("witness lost enrollment reservations while open")
        if objects == _EXTENDED_OBJECTS:
            self._journal = _MIXED_JOURNAL
        elif objects == _EXPECTED_OBJECTS:
            if self._journal == _MIXED_JOURNAL:
                raise WitnessError("witness lost its reference ends while open")
        else:
            raise WitnessError("file is not a revocation witness")
        meta = self._conn.execute("SELECT schema_version, store_id, witness_nonce, initialized_at_ms, genesis_digest"
                                  " FROM wtn_meta LIMIT 2").fetchall()
        if len(meta) != 1 or meta[0][:2] != (WITNESS_SCHEMA_VERSION, self._store_id):
            raise WitnessError("file is not an initialized revocation witness for this store id")
        _, _, nonce, initialized_at_ms, genesis = meta[0]
        if (not isinstance(nonce, str) or not _NONCE.fullmatch(nonce) or not _is_ms(initialized_at_ms)
                or genesis != _genesis_digest(self._store_id, nonce, initialized_at_ms)):
            raise WitnessError("witness genesis is malformed")
        if self._meta is not None and meta[0] != self._meta:
            raise WitnessError("witness was replaced while open")
        if reservations:
            self._verify_reservations(genesis)
        start = self._verified or _ChainPoint(0, genesis, initialized_at_ms)
        last = self._conn.execute("SELECT max(sequence) FROM wtn_stops").fetchone()[0] or 0
        if self._journal == _MIXED_JOURNAL:
            last_end = self._conn.execute("SELECT max(sequence) FROM wtn_reference_ends").fetchone()[0]
            if last_end is None:
                raise WitnessError("witness extension has no reference ends")
            last = max(last, last_end)
        if last < start.sequence:
            raise WitnessError("witness moved backwards while open; it may have been restored")
        if last > MAX_WITNESS_STOPS:
            raise WitnessError("witness holds more stops than allowed")
        if start.sequence >= 1:
            row = self._conn.execute(f"SELECT digest FROM ({self._journal}) WHERE sequence = ?",
                                     (start.sequence,)).fetchone()
            if row is None or row[0] != start.digest:
                raise WitnessError("witness was replaced while open")
        point = start
        for row in self._conn.execute(f"SELECT * FROM ({self._journal}) WHERE sequence > ? ORDER BY sequence",
                                      (start.sequence,)):
            record = self._record(row, point)
            point = _ChainPoint(record.sequence, record.digest, record.published_at_ms)
        if point.sequence != last:
            raise WitnessError("witness stop chain is malformed")
        self._meta, self._verified = meta[0], point
        return point

    def _verify_reservations(self, genesis: str) -> None:
        position, previous = self._reservation_head or (0, genesis)
        last = self._conn.execute("SELECT max(position) FROM wtn_reservations").fetchone()[0]
        if last is None or last < position or last > MAX_ENROLLMENT_RESERVATIONS:
            raise WitnessError("invalid enrollment reservation count")
        if position:
            row = self._conn.execute("SELECT digest FROM wtn_reservations WHERE position = ?", (position,)).fetchone()
            if row != (previous,):
                raise WitnessError("enrollment reservations were replaced while open")
        for row in self._conn.execute("SELECT position, intent_tag, reference_tag, binding_tag, digest"
                                      " FROM wtn_reservations WHERE position > ? ORDER BY position", (position,)):
            tags = row[1:4]
            if (row[0] != position + 1 or not all(isinstance(t, str) and _HEX_DIGEST.fullmatch(t) for t in tags)
                    or row[4] != _reservation_digest(row[0], tags, previous)):
                raise WitnessError("invalid enrollment reservation chain")
            position, previous = row[0], row[4]
        self._reservation_head = position, previous

    def _point_at(self, sequence: int) -> _ChainPoint:
        """The chain point at a sequence the caller has just verified to be at or below the head."""
        if sequence == 0:
            _, _, _, initialized_at_ms, genesis = self._meta
            return _ChainPoint(0, genesis, initialized_at_ms)
        row = self._conn.execute(f"SELECT digest, published_at_ms FROM ({self._journal}) WHERE sequence = ?",
                                 (sequence,)).fetchone()
        if row is None or not isinstance(row[0], str) or not _is_ms(row[1]):
            raise WitnessError("witness stop chain is malformed")
        return _ChainPoint(sequence, row[0], row[1])  # the digest itself is checked by the next stop's link

    def _find(self, column: str, value: str) -> StopRecord | None:
        """The stop whose ``column`` (stop_id or consent_id, both UNIQUE) equals ``value``, re-verified."""
        if column not in ("stop_id", "consent_id"):  # interpolated into SQL below: fixed names only
            raise ValueError("unsupported lookup column")
        row = self._conn.execute(f"SELECT {_STOP_COLUMNS} FROM wtn_stops WHERE {column} = ?", (value,)).fetchone()
        if row is None:
            return None
        if not _is_ms(row[0]) or row[0] < 1:
            raise WitnessError("witness stop chain is malformed")
        return self._consent_record(row, self._point_at(row[0] - 1))

    def _record(self, row: tuple, previous: _ChainPoint) -> StopRecord | ReferenceEndStop:
        sequence, stop_id, kind, consent_id, published_at_ms, previous_digest, digest, reference_id, reason = row
        if kind != STOP_KIND_REFERENCE_ENDED:
            return self._consent_record(row[:7], previous)
        if not (stop_id is None and consent_id is None and _is_ms(sequence) and sequence == previous.sequence + 1
                and isinstance(reference_id, str) and _REFERENCE_ID.fullmatch(reference_id)
                and isinstance(reason, str) and reason in REFERENCE_END_REASONS
                and _is_ms(published_at_ms) and published_at_ms >= previous.published_at_ms
                and previous_digest == previous.digest
                and digest == _end_digest(self._store_id, sequence, reference_id, reason, published_at_ms,
                                          previous_digest)):
            raise WitnessError("witness reference end is malformed")
        return ReferenceEndStop(reference_id, reason, published_at_ms,
                                LedgerCheckpoint(previous.sequence, previous_digest), LedgerCheckpoint(sequence, digest))

    def _consent_record(self, row: tuple, previous: _ChainPoint) -> StopRecord:
        sequence, stop_id, kind, consent_id, published_at_ms, previous_digest, digest = row
        well_formed = (
            sequence == previous.sequence + 1 and _is_ms(sequence)
            and kind == STOP_KIND_CONSENT_REVOKED
            and isinstance(stop_id, str) and _STOP_ID.fullmatch(stop_id) is not None
            and isinstance(consent_id, str) and _CONSENT_ID.fullmatch(consent_id) is not None
            and _is_ms(published_at_ms) and published_at_ms >= previous.published_at_ms
            and previous_digest == previous.digest
            and digest == _stop_digest(self._store_id, sequence, stop_id, consent_id, published_at_ms,
                                       previous_digest)
        )
        if not well_formed:
            raise WitnessError("witness stop chain is malformed")
        return StopRecord(sequence, stop_id, kind, consent_id, published_at_ms, previous_digest, digest)


def replay_stops(
    witness: RevocationWitness, store: ReferenceStore, *, max_stops: int = MAX_STOPS_PER_READ
) -> ReplayResult:
    """Applies up to ``max_stops`` witness stops the store lacks, in chain order, one store transaction each.

    Use it after a restart, after restoring the store, and after every publication: a stop that was published but
    not applied (for example, the process stopped in between) is applied here. Refuses with ReplayRefused, applying
    nothing, if the store belongs to another store id, or its applied checkpoint is ahead of the witness head or
    not on the chain. The witness never adopts the store's checkpoint. Call again while ``caught_up`` is False.
    """
    if not _is_ms(max_stops) or not 1 <= max_stops <= MAX_STOPS_PER_READ:
        raise ValueError(f"max_stops must be an integer in [1, {MAX_STOPS_PER_READ}]")
    if store.store_id != witness.store_id:
        raise ReplayRefused("reference store and witness belong to different store ids")
    applied = store.applied_checkpoint()
    head = witness.head()
    if applied.sequence > head.sequence:
        raise ReplayRefused("reference store is ahead of the witness; the witness may have been restored")
    if witness.checkpoint_at(applied.sequence) != applied:
        raise ReplayRefused("applied checkpoint is not on the witness chain")
    stops = witness.list_stops(after_sequence=applied.sequence, limit=max_stops)
    applied_count = 0
    for stop in stops:
        if isinstance(stop, ReferenceEndStop):
            applied_count += store.apply_reference_end(stop)
        else:
            applied_count += store.apply_consent_revocation(stop.store_stop())
    # A stop can be published while this batch is being applied. Do not signal completion against a stale head.
    reached = store.applied_checkpoint()
    return ReplayResult(applied=applied_count, caught_up=reached == witness.head())


# --- files, digests and inputs ------------------------------------------------------------------------------------

def _witness_file(witness_dir: Path, store_path: Path) -> Path:
    """Validates the caller's witness directory and returns the witness file path inside it."""
    if not isinstance(witness_dir, Path) or not witness_dir.is_absolute():
        raise WitnessError("witness_dir must be an absolute Path supplied by the caller")
    try:
        info = os.lstat(witness_dir)
    except FileNotFoundError:
        raise WitnessError("witness directory does not exist") from None
    if not stat.S_ISDIR(info.st_mode):
        raise WitnessError("witness directory must be a real directory, not a symbolic link or file")
    if info.st_uid != os.getuid() or info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise WitnessError("witness directory must be owned by this user and not writable by group or others")
    witness_real = witness_dir.resolve(strict=True)
    store_dir = Path(store_path).resolve().parent
    if witness_real.is_relative_to(store_dir) or store_dir.is_relative_to(witness_real):
        raise WitnessError("witness directory must be separate from the reference store's directory")
    path = witness_real / WITNESS_FILENAME
    try:
        file_info = os.lstat(path)
    except FileNotFoundError:
        return path  # initialize creates it; open refuses it in _connect
    if not stat.S_ISREG(file_info.st_mode):
        raise WitnessError("witness file must be a regular file, not a symbolic link")
    if file_info.st_uid != os.getuid() or file_info.st_mode & (stat.S_IWGRP | stat.S_IWOTH) or file_info.st_nlink != 1:
        raise WitnessError("witness file must be owner-controlled and must not have a second link")
    return path


def _connect(path: Path, busy_timeout_ms: int) -> sqlite3.Connection:
    """mode=rw never creates a file. Rollback journal and synchronous=FULL: a returned COMMIT is on disk."""
    if not path.exists():
        raise WitnessError("witness file does not exist; initialize it explicitly")
    conn = None
    try:
        conn = sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True, isolation_level=None,
                               timeout=busy_timeout_ms / 1000)
        conn.execute("PRAGMA synchronous = FULL")
        conn.execute("PRAGMA trusted_schema = OFF")
        journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    except sqlite3.Error as exc:
        if conn is not None:
            conn.close()
        raise WitnessError("witness file cannot be opened") from exc
    if journal_mode != "delete":
        conn.close()
        raise WitnessError("witness file must use the rollback journal")
    return conn


def _fsync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _digest(fields: dict[str, object]) -> str:
    canonical = json.dumps({"domain": _DIGEST_DOMAIN, **fields}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _genesis_digest(store_id: str, nonce: str, initialized_at_ms: int) -> str:
    return _digest({"kind": "genesis", "schema_version": WITNESS_SCHEMA_VERSION, "store_id": store_id,
                    "witness_nonce": nonce, "initialized_at_ms": initialized_at_ms})


def _stop_digest(store_id: str, sequence: int, stop_id: str, consent_id: str, published_at_ms: int,
                 previous_digest: str) -> str:
    return _digest({"kind": STOP_KIND_CONSENT_REVOKED, "store_id": store_id, "sequence": sequence,
                    "stop_id": stop_id, "consent_id": consent_id, "published_at_ms": published_at_ms,
                    "previous_digest": previous_digest})


def _end_digest(store_id: str, sequence: int, reference_id: str, reason: str, published_at_ms: int,
                previous_digest: str) -> str:
    return _digest({"kind": STOP_KIND_REFERENCE_ENDED, "store_id": store_id, "sequence": sequence,
                    "reference_id": reference_id, "reason": reason, "published_at_ms": published_at_ms,
                    "previous_digest": previous_digest})


def _reservation_digest(position: int, tags: tuple[str, str, str], previous: str) -> str:
    return _digest({"kind": "enrollment", "position": position, "tags": tags, "previous_digest": previous})


def _read_clock(clock_ms: Callable[[], int]) -> int:
    try:
        now_ms = clock_ms()
    except Exception as exc:
        raise WitnessClockError("clock is unavailable") from exc
    if not _is_ms(now_ms):
        raise WitnessClockError("clock returned an invalid time")
    return now_ms


def _check_store_id(store_id: object) -> None:
    if not isinstance(store_id, str) or not _STORE_ID.fullmatch(store_id):
        raise ValueError(f"store_id must match {STORE_ID_PATTERN}")


def _check_consent_id(consent_id: object) -> None:
    if not isinstance(consent_id, str) or not _CONSENT_ID.fullmatch(consent_id):
        raise ValueError(f"consent_id must match {CONSENT_ID_PATTERN}")
