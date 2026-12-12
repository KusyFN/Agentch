"""Encrypted SQLite storage slice for retained voice references (Issue #66, library only, not wired in).

Nothing in the worker, API, MCP server, CLI or scheduler imports this module. It adds no setting, route or default,
it never touches the main Agentch database, and it needs the optional ``voice-references`` extra (through
``agentch.voice_reference_envelope``). It is a storage integration library, not a production reference store.

What it does
------------
* :func:`initialize_reference_store` creates a NEW, separate SQLite file (it refuses an existing path) with the
  ``vrs_`` tables, the store id and the applied checkpoint taken from a validated trusted stamp.
* :func:`open_reference_store` opens an initialized file read-write without creating it. A missing, partial or
  foreign schema raises :class:`ReferenceStoreError`; nothing is created or repaired on open or read.
* :meth:`ReferenceStore.retain` stores one reference: binding metadata plus the AES-256-GCM envelope sealed here.
  The envelope is the only persisted payload. The write commits only if ``check_retain`` allows, both before the
  insert and again, with a new stamp, immediately before COMMIT. Any failure rolls the whole transaction back.
* :meth:`ReferenceStore.open_for_match` returns the opened payload only if ``check_match`` allows. The envelope
  table is not read before that decision, and the payload is withheld unless a second stamp, read just before
  returning, still equals the applied checkpoint and the policy still allows.

Freshness, restore and clocks
-----------------------------
The authoritative checkpoint comes only from the injected :class:`TrustedCheckpointSource`, never from this file.
Each :class:`TrustedCheckpointStamp` names the store id and carries the source's own observation time. A stamp that
is unavailable, raises, is malformed, names another store, lies in the local future or is older than
:data:`MAX_TRUSTED_STAMP_AGE_MS` is refused. The policy is evaluated at the stamp's own time (never replaced by a
newer one), and the injected local clock must also be before the consent expiry and the audio deadline. An applied
checkpoint behind the stamp, for example in a restored older file, is refused before any envelope access.
The trusted source must belong to this deployment and live outside every file that can be restored with this one;
this module cannot prove that. The rechecks narrow, but do not remove, races with other systems: a stop published
after the last recheck is not seen by a caller that already holds the bytes.

Not implemented here
--------------------
Consent provisioning, applying stops (tombstones, revocations, checkpoint advance), reconciliation and replay,
erasure, sweeping, key management and rotation. No claim of secure deletion is made: SQLite may keep old pages, and
Python cannot wipe the returned bytes.
"""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from agentch.voice_match_preview import ExtractorSpec
from agentch.voice_reference_eligibility import (
    ALLOWED,
    REFERENCE_ID_PATTERN,
    EligibilityDecision,
    LedgerCheckpoint,
    LedgerFreshnessEvidence,
    MatchRequest,
    MAX_TOMBSTONES,
    PROPOSED_MAX_REFERENCES_TOTAL,
    ReferenceBinding,
    ReferenceTombstone,
    ReuseConsent,
    ReuseEligibilityInputError,
    _check_reference,
    _check_request,
    _checkpoint_is_well_formed,
    _is_ms,
    check_match,
    check_retain,
)
from agentch.voice_reference_envelope import (
    MAX_ENVELOPE_BYTES,
    MIN_ENVELOPE_BYTES,
    ReferenceEnvelopeOpenError,
    _check_key,
    _check_key_id,
    open_reference_payload,
    seal_reference_payload,
)

SCHEMA_VERSION = 1
STORE_ID_PATTERN = r"^vrs_[0-9a-f]{32}$"
# Proposed bound: a stamp older than this by the local clock is stale. Not decided for production.
MAX_TRUSTED_STAMP_AGE_MS = 5_000
ENVELOPE_TABLE = "vrs_envelopes"

_SCHEMA = f"""
CREATE TABLE vrs_meta (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1), schema_version INTEGER NOT NULL, store_id TEXT NOT NULL
);
CREATE TABLE vrs_applied_checkpoint (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1), sequence INTEGER NOT NULL, digest TEXT NOT NULL
);
CREATE TABLE vrs_consents (
    consent_id TEXT PRIMARY KEY, subject_person_id TEXT NOT NULL, purposes TEXT NOT NULL,
    expires_at_ms INTEGER NOT NULL, revoked_at_ms INTEGER
);
CREATE TABLE vrs_references (
    reference_id TEXT PRIMARY KEY, person_id TEXT NOT NULL, consent_id TEXT NOT NULL,
    source_intent_id TEXT NOT NULL, source_recording_id TEXT NOT NULL,
    extractor_namespace TEXT NOT NULL, extractor_fingerprint TEXT NOT NULL, extractor_dimension INTEGER NOT NULL,
    audio_deadline_ms INTEGER NOT NULL, key_id TEXT NOT NULL
);
CREATE TABLE {ENVELOPE_TABLE} (
    reference_id TEXT PRIMARY KEY REFERENCES vrs_references(reference_id),
    envelope BLOB NOT NULL CHECK (typeof(envelope) = 'blob'
        AND length(envelope) BETWEEN {MIN_ENVELOPE_BYTES} AND {MAX_ENVELOPE_BYTES})
);
CREATE TABLE vrs_tombstones (reference_id TEXT PRIMARY KEY, reason TEXT NOT NULL, ended_at_ms INTEGER NOT NULL)
"""
_EXPECTED_TABLES = frozenset(
    {"vrs_meta", "vrs_applied_checkpoint", "vrs_consents", "vrs_references", ENVELOPE_TABLE, "vrs_tombstones"}
)
_BINDING_COLUMNS = (
    "reference_id, person_id, consent_id, source_intent_id, source_recording_id,"
    " extractor_namespace, extractor_fingerprint, extractor_dimension, audio_deadline_ms"
)
_STORE_ID = re.compile(STORE_ID_PATTERN)
_REFERENCE_ID = re.compile(REFERENCE_ID_PATTERN)


class ReferenceStoreError(RuntimeError):
    """The file cannot be created or opened as an initialized store. Fixed messages: no path, id or key."""


@dataclass(frozen=True)
class TrustedCheckpointStamp:
    """One reading of the authoritative revocation checkpoint, time-stamped by the trusted source itself."""

    store_id: str                # the store this reading is for
    checkpoint: LedgerCheckpoint
    observed_at_ms: int          # the source's own clock reading; never taken from this database


class TrustedCheckpointSource(Protocol):
    """Reads the authoritative checkpoint from outside every restorable copy of the store. Injected by the caller."""

    def read_stamp(self, store_id: str) -> TrustedCheckpointStamp: ...


@dataclass(frozen=True)
class OpenResult:
    """An eligibility-style decision and, only when it is allowed, the opened payload."""

    decision: EligibilityDecision
    payload: bytes | None = None


class _Denied(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def initialize_reference_store(
    path: Path, *, store_id: str, trusted_source: TrustedCheckpointSource, clock_ms: Callable[[], int]
) -> None:
    """Creates a new store file at ``path`` (refused if anything exists there) with the stamp's checkpoint applied."""
    _check_store_id(store_id)
    try:
        stamp, _ = _read_stamp(trusted_source, store_id, clock_ms)
    except _Denied as denied:
        raise ReferenceStoreError(f"trusted checkpoint not usable for initialization: {denied.code}") from None
    try:
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        raise ReferenceStoreError("path already exists; initialization never reuses a file") from None
    try:
        conn = _connect(path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            for statement in _SCHEMA.split(";"):
                conn.execute(statement)
            conn.execute("INSERT INTO vrs_meta VALUES (1, ?, ?)", (SCHEMA_VERSION, store_id))
            conn.execute("INSERT INTO vrs_applied_checkpoint VALUES (1, ?, ?)",
                         (stamp.checkpoint.sequence, stamp.checkpoint.digest))
            conn.execute("COMMIT")
        finally:
            conn.close()
    except BaseException:
        os.unlink(path)  # created by this call and holds no committed store
        raise


def open_reference_store(
    path: Path, *, store_id: str, trusted_source: TrustedCheckpointSource, clock_ms: Callable[[], int]
) -> ReferenceStore:
    """Opens an initialized store; never creates, migrates or repairs. Close it with ``close()``."""
    _check_store_id(store_id)
    conn = _connect(path)
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        initialized = tables == _EXPECTED_TABLES
        meta = conn.execute("SELECT schema_version, store_id FROM vrs_meta").fetchall() if initialized else []
        checkpoints = conn.execute("SELECT count(*) FROM vrs_applied_checkpoint").fetchone()[0] if initialized else 0
    except sqlite3.DatabaseError:
        conn.close()
        raise ReferenceStoreError("file is not a readable reference store") from None
    if meta != [(SCHEMA_VERSION, store_id)] or checkpoints != 1:
        conn.close()
        raise ReferenceStoreError("file is not an initialized reference store for this store id")
    return ReferenceStore(conn, store_id, trusted_source, clock_ms)


class ReferenceStore:
    """One explicit connection to one store file. Each operation runs in its own explicit transaction."""

    def __init__(
        self, conn: sqlite3.Connection, store_id: str, source: TrustedCheckpointSource, clock_ms: Callable[[], int]
    ) -> None:
        self._conn = conn
        self._store_id = store_id
        self._source = source
        self._clock_ms = clock_ms

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ReferenceStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def retain(self, binding: ReferenceBinding, payload: bytes, *, key: bytes, key_id: str) -> EligibilityDecision:
        """Seals ``payload`` for ``binding`` and commits metadata plus envelope together, only if eligibility allows.

        ``key`` is used for this call only; it is never stored or logged. Invalid caller input raises the
        eligibility or envelope input error, and nothing is written.
        """
        _check_reference("binding", binding)
        _check_key(key)
        _check_key_id(key_id)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._decide_retain(binding, inserted=False)
            envelope = seal_reference_payload(payload, binding, key=key, key_id=key_id)
            extractor = binding.extractor
            self._conn.execute(
                "INSERT INTO vrs_references VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (binding.reference_id, binding.person_id, binding.consent_id, binding.source_intent_id,
                 binding.source_recording_id, extractor.namespace, extractor.fingerprint, extractor.dimension,
                 binding.audio_deadline_ms, key_id),
            )
            self._conn.execute(f"INSERT INTO {ENVELOPE_TABLE} VALUES (?, ?)", (binding.reference_id, envelope))
            self._decide_retain(binding, inserted=True)  # new stamp and expiry check just before COMMIT
            self._conn.execute("COMMIT")
        except _Denied as denied:
            self._conn.execute("ROLLBACK")
            return EligibilityDecision(allowed=False, code=denied.code)
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        return EligibilityDecision(allowed=True, code=ALLOWED)

    def open_for_match(self, reference_id: str, request: MatchRequest, *, key: bytes, key_id: str) -> OpenResult:
        """Returns the opened payload only if eligibility allows now; otherwise a refusal code and no bytes.

        An initial policy or freshness refusal never reads the envelope table or decrypts. Allowed bytes may go
        only to the match preview,
        whose result still needs a human. ``key`` is never stored or logged.
        """
        if not isinstance(reference_id, str) or not _REFERENCE_ID.fullmatch(reference_id):
            raise ReuseEligibilityInputError(f"reference_id must match {REFERENCE_ID_PATTERN}")
        _check_request(request)
        _check_key(key)
        _check_key_id(key_id)
        self._conn.execute("BEGIN DEFERRED")
        try:
            binding, stored_key_id = self._decide_match(reference_id, request)
            if stored_key_id != key_id:
                raise _Denied("envelope_rejected")
            payload = self._open_envelope(binding, key=key, key_id=key_id)
            self._decide_match(reference_id, request)  # new stamp and expiry check just before returning
        except _Denied as denied:
            return OpenResult(EligibilityDecision(allowed=False, code=denied.code))
        finally:
            self._conn.execute("COMMIT")  # read-only: ends the snapshot
        return OpenResult(EligibilityDecision(allowed=True, code=ALLOWED), payload)

    # --- decisions: they read metadata only, never the envelope table --------------------------------------------

    def _decide_retain(self, binding: ReferenceBinding, *, inserted: bool) -> None:
        stamp, local_now = self._stamp_matching_applied()
        consent = self._consent(binding.consent_id)
        try:
            live = [item for item in self._live_bindings() if not (inserted and item == binding)]
            decision = check_retain(binding, consent, live_references=live, tombstones=self._tombstones(),
                                    ledger=_evidence(stamp, self._applied()), now_ms=stamp.observed_at_ms)
        except ReuseEligibilityInputError:
            raise _Denied("stored_metadata_invalid") from None  # the caller's binding was validated before
        _require_allowed_now(decision, binding, consent, local_now)

    def _decide_match(self, reference_id: str, request: MatchRequest) -> tuple[ReferenceBinding, object]:
        stamp, local_now = self._stamp_matching_applied()
        row = self._conn.execute(f"SELECT {_BINDING_COLUMNS}, key_id FROM vrs_references WHERE reference_id = ?",
                                 (reference_id,)).fetchone()
        if row is None:
            raise _Denied("reference_unknown")
        binding = _binding_from_row(row)
        consent = self._consent(binding.consent_id)
        try:
            decision = check_match(binding, consent, request=request, tombstones=self._tombstones(),
                                   ledger=_evidence(stamp, self._applied()), now_ms=stamp.observed_at_ms)
        except ReuseEligibilityInputError:
            raise _Denied("stored_metadata_invalid") from None  # the request was validated before
        _require_allowed_now(decision, binding, consent, local_now)
        return binding, row[9]

    def _stamp_matching_applied(self) -> tuple[TrustedCheckpointStamp, int]:
        """A newly read, valid, fresh stamp that equals this file's applied checkpoint in the open transaction."""
        stamp, local_now = _read_stamp(self._source, self._store_id, self._clock_ms)
        applied = self._applied()
        if not _checkpoint_is_well_formed(applied):
            raise _Denied("stored_metadata_invalid")
        if applied.sequence < stamp.checkpoint.sequence:
            raise _Denied("store_behind_authority")  # for example a restored older copy
        if applied != stamp.checkpoint:
            raise _Denied("checkpoint_mismatch")
        return stamp, local_now

    def _open_envelope(self, binding: ReferenceBinding, *, key: bytes, key_id: str) -> bytes:
        """Only after an allowed decision. Checks type and size first, then selects and opens the bytes."""
        shape = self._conn.execute(f"SELECT typeof(envelope), length(envelope) FROM {ENVELOPE_TABLE}"
                                   " WHERE reference_id = ?", (binding.reference_id,)).fetchone()
        if shape is None or shape[0] != "blob" or not MIN_ENVELOPE_BYTES <= shape[1] <= MAX_ENVELOPE_BYTES:
            raise _Denied("envelope_invalid")
        (envelope,) = self._conn.execute(f"SELECT envelope FROM {ENVELOPE_TABLE} WHERE reference_id = ?",
                                         (binding.reference_id,)).fetchone()
        try:
            return open_reference_payload(envelope, binding, key=key, key_id=key_id)
        except ReferenceEnvelopeOpenError:
            raise _Denied("envelope_rejected") from None

    # --- metadata reads ----------------------------------------------------------------------------------------

    def _applied(self) -> LedgerCheckpoint:
        rows = self._conn.execute("SELECT sequence, digest FROM vrs_applied_checkpoint LIMIT 2").fetchall()
        if len(rows) != 1:
            raise _Denied("stored_metadata_invalid")
        return LedgerCheckpoint(sequence=rows[0][0], digest=rows[0][1])

    def _consent(self, consent_id: str) -> ReuseConsent | None:
        row = self._conn.execute("SELECT consent_id, subject_person_id, purposes, expires_at_ms, revoked_at_ms"
                                 " FROM vrs_consents WHERE consent_id = ?", (consent_id,)).fetchone()
        if row is None or not isinstance(row[2], str):
            return None  # absent or malformed: no consent, never repaired
        return ReuseConsent(row[0], row[1], frozenset(row[2].split(",")), row[3], row[4])

    def _live_bindings(self) -> list[ReferenceBinding]:
        rows = self._conn.execute(f"SELECT {_BINDING_COLUMNS} FROM vrs_references WHERE reference_id NOT IN"
                                  " (SELECT reference_id FROM vrs_tombstones) ORDER BY reference_id LIMIT ?",
            (PROPOSED_MAX_REFERENCES_TOTAL + 1,),
        ).fetchall()
        if len(rows) > PROPOSED_MAX_REFERENCES_TOTAL:
            raise _Denied("stored_metadata_invalid")
        return [_binding_from_row(row) for row in rows]

    def _tombstones(self) -> list[ReferenceTombstone]:
        rows = self._conn.execute(
            "SELECT reference_id, reason, ended_at_ms FROM vrs_tombstones LIMIT ?", (MAX_TOMBSTONES + 1,),
        ).fetchall()
        if len(rows) > MAX_TOMBSTONES:
            raise _Denied("stored_metadata_invalid")
        return [ReferenceTombstone(*row) for row in rows]


def _binding_from_row(row: tuple) -> ReferenceBinding:
    return ReferenceBinding(row[0], row[1], row[2], row[3], row[4], ExtractorSpec(row[5], row[6], row[7]), row[8])


def _evidence(stamp: TrustedCheckpointStamp, applied: LedgerCheckpoint) -> LedgerFreshnessEvidence:
    # The authoritative side and its read time come only from the stamp; the applied side only from this file.
    return LedgerFreshnessEvidence(authoritative=stamp.checkpoint, authoritative_read_at_ms=stamp.observed_at_ms,
                                   applied=applied)


def _read_stamp(
    source: TrustedCheckpointSource, store_id: str, clock_ms: Callable[[], int]
) -> tuple[TrustedCheckpointStamp, int]:
    """Returns a valid stamp and the local clock reading. Unavailable, malformed, foreign, future or stale: refused."""
    try:
        stamp = source.read_stamp(store_id)
    except Exception:
        raise _Denied("trusted_stamp_unavailable") from None
    if (
        not isinstance(stamp, TrustedCheckpointStamp)
        or stamp.store_id != store_id
        or not _checkpoint_is_well_formed(stamp.checkpoint)
        or not _is_ms(stamp.observed_at_ms)
    ):
        raise _Denied("trusted_stamp_invalid")
    try:
        local_now = clock_ms()
    except Exception:
        raise _Denied("trusted_stamp_stale") from None
    if not _is_ms(local_now) or not 0 <= local_now - stamp.observed_at_ms <= MAX_TRUSTED_STAMP_AGE_MS:
        raise _Denied("trusted_stamp_stale")
    return stamp, local_now


def _require_allowed_now(
    decision: EligibilityDecision, binding: ReferenceBinding, consent: ReuseConsent | None, local_now: int
) -> None:
    if not decision.allowed:
        raise _Denied(decision.code)
    # An allowed decision implies a ReuseConsent. The policy ran at the stamp's earlier time; the local clock must
    # not already be past either deadline.
    if not isinstance(consent, ReuseConsent) or local_now >= consent.expires_at_ms:
        raise _Denied("reuse_consent_expired")
    if local_now >= binding.audio_deadline_ms:
        raise _Denied("audio_expired")


def _connect(path: Path) -> sqlite3.Connection:
    # mode=rw never creates a file. Autocommit mode, so every transaction above is explicit.
    conn = None
    try:
        conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=rw", uri=True, isolation_level=None)
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA trusted_schema = OFF")
    except sqlite3.Error:
        if conn is not None:
            conn.close()
        raise ReferenceStoreError("reference store file cannot be opened") from None
    return conn


def _check_store_id(store_id: object) -> None:
    if not isinstance(store_id, str) or not _STORE_ID.fullmatch(store_id):
        raise ReferenceStoreError(f"store_id must match {STORE_ID_PATTERN}")
