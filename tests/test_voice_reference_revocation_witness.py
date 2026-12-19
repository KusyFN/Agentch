"""SYNTHETIC-only tests for the local revocation witness (agentch/voice_reference_revocation_witness.py).

Every test uses separate directories under ``tmp_path``: one for the real encrypted reference store, one for the
witness and, where a recording archive is modelled, one for a dummy archive file. The payload is a fixed ASCII
dummy, the key is a fixed test-only constant, and every id is synthetic. No audio, voice data or real archive is
read. Consent rows are inserted by raw SQL as controlled fixtures, because the library does not provision consent.

A "crash" is an exception that leaves a transaction uncommitted and closes the connection. A "restart" opens new
connections. Neither is a killed OS process or a power loss, so on-disk durability is not verified here.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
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
    FakeTrustedSource,
    _assert_denied_without_envelope_access,
    _open,
    _raw,
    _retain,
    _row_counts,
    _traced_open,
    binding,
)

from agentch import voice_reference_revocation_witness as witness_module
from agentch.voice_reference_eligibility import (
    PURPOSE_RETAIN_REFERENCE,
    PURPOSE_SUGGEST_FOR_HUMAN_REVIEW,
    LedgerCheckpoint,
)
from agentch.voice_reference_revocation_witness import (
    MAX_STOPS_PER_READ,
    WITNESS_FILENAME,
    ReplayRefused,
    ReplayResult,
    RevocationWitness,
    StaleWitnessHead,
    StopConflict,
    StopRecord,
    WitnessClockError,
    WitnessError,
    initialize_revocation_witness,
    open_revocation_witness,
    replay_stops,
)
from agentch.voice_reference_store import (
    StopNotApplicable,
    TrustedCheckpointStamp,
    initialize_reference_store,
    open_reference_store,
)

TEST_ONLY_KEY = b"\x11" * 32  # fixed TEST-ONLY key; it protects nothing real
OTHER_CONSENT = "vrc_" + "2" * 32
THIRD_CONSENT = "vrc_" + "3" * 32
STOP_1 = "vst_" + "1" * 32
STOP_2 = "vst_" + "2" * 32
STOP_3 = "vst_" + "3" * 32
ARCHIVED_RECORDING = "rec_" + "a2" * 16  # a synthetic id only; no recording exists


# --- fixtures and helpers ----------------------------------------------------------------------------------------

@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def _private_dir(path: Path) -> Path:
    path.mkdir(mode=0o700)
    path.chmod(0o700)
    return path


@pytest.fixture
def store_dir(tmp_path: Path) -> Path:
    return _private_dir(tmp_path / "reference-store-domain")


@pytest.fixture
def witness_dir(tmp_path: Path) -> Path:
    return _private_dir(tmp_path / "witness-domain")


@pytest.fixture
def store_path(store_dir: Path) -> Path:
    return store_dir / "testonly-voice-reference-store.sqlite3"


@pytest.fixture
def witness_file(witness_dir: Path) -> Path:
    return witness_dir / WITNESS_FILENAME


@pytest.fixture
def witness(witness_dir: Path, store_path: Path, clock: FakeClock) -> Iterator[RevocationWitness]:
    """A witness at its genesis and a real encrypted store, trusting it, that holds REF_1 under CONSENT."""
    initialize_revocation_witness(witness_dir, store_id=STORE_ID, store_path=store_path, clock_ms=clock)
    opened = open_revocation_witness(witness_dir, store_id=STORE_ID, store_path=store_path, clock_ms=clock)
    initialize_reference_store(store_path, store_id=STORE_ID, trusted_source=opened, clock_ms=clock)
    _raw(store_path, "INSERT INTO vrs_consents VALUES (?, ?, ?, ?, NULL)",
         (CONSENT, PERSON, f"{PURPOSE_RETAIN_REFERENCE},{PURPOSE_SUGGEST_FOR_HUMAN_REVIEW}", CONSENT_EXPIRES_MS))
    _retain(store_path, opened, clock, TEST_ONLY_KEY)
    clock.now_ms += 1_000  # later stops get a distinct injected time
    yield opened
    opened.close()


def _reopen(witness_dir: Path, store_path: Path, clock: FakeClock, **options) -> RevocationWitness:
    """A restart: a new connection that sees only what the witness file committed."""
    return open_revocation_witness(witness_dir, store_id=STORE_ID, store_path=store_path, clock_ms=clock, **options)


def _publish(witness: RevocationWitness, consent_id: str = CONSENT, stop_id: str = STOP_1) -> StopRecord:
    return witness.publish_consent_revocation(stop_id=stop_id, consent_id=consent_id, expected_head=witness.head())


def _replay(witness: RevocationWitness, store_path: Path, clock: FakeClock, **options) -> ReplayResult:
    with _open(store_path, witness, clock) as store:
        return replay_stops(witness, store, **options)


def _revoke(witness: RevocationWitness, store_path: Path, clock: FakeClock) -> StopRecord:
    """The recommended flow: publish durably to the witness first, then replay onto the store."""
    record = _publish(witness)
    assert _replay(witness, store_path, clock) == ReplayResult(applied=1, caught_up=True)
    return record


def _retain_ref_2(store_path: Path, source, clock: FakeClock) -> str:
    with _open(store_path, source, clock) as store:
        return store.retain(binding(REF_2, ARCHIVED_RECORDING), PAYLOAD, key=TEST_ONLY_KEY, key_id=KEY_ID).code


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


def _revoked_state(record: StopRecord) -> tuple:
    return ([(record.sequence, record.digest)], [(REF_1, "consent_revoked", record.published_at_ms)],
            [(CONSENT, record.published_at_ms)], (1, 0))


class SimulatedProcessStop(BaseException):
    """Raised by a fake clock to stop a call midway, as a process stop would."""


def test_expiring_one_reference_survives_restart_and_restore_without_revoking_its_sibling(
    witness, witness_dir, store_path, clock, monkeypatch, tmp_path
):
    assert _retain_ref_2(store_path, witness, clock) == "allowed"
    backup = tmp_path / "both-live.sqlite3"
    _copy_db(store_path, backup)
    genesis = witness.head()
    stop, = witness.publish_reference_ends(((REF_1, "audio_expired"),), expected_head=genesis)
    assert stop.previous == genesis
    assert witness.stop_for_consent(CONSENT) is None
    witness.close()
    with _reopen(witness_dir, store_path, clock) as restarted:
        assert restarted.list_stops(after_sequence=0, limit=10) == (stop,)
        for restored in (False, True):
            if restored:
                _copy_db(backup, store_path)
            _assert_denied_without_envelope_access(_match(store_path, restarted, clock, monkeypatch),
                                                   "store_behind_authority")
            assert _replay(restarted, store_path, clock) == ReplayResult(1, True)
            assert _replay(restarted, store_path, clock) == ReplayResult(0, True)
            assert _data_state(store_path) == ([(1, stop.digest)], [(REF_1, "audio_expired", clock.now_ms)],
                                               [(CONSENT, None)], (2, 1))
            assert _raw(store_path, "SELECT reference_id FROM vrs_envelopes") == [(REF_2,)]
            _assert_denied_without_envelope_access(_match(store_path, restarted, clock, monkeypatch),
                                                   "reference_ended")


def test_mixed_stops_replay_in_order_across_page_boundaries(witness, store_path, clock):
    first = _publish(witness, OTHER_CONSENT, STOP_1)
    ended = witness.publish_reference_ends(((REF_1, "unlinked"), (REF_2, "consent_expired")),
                                           expected_head=first.checkpoint)
    last = _publish(witness, CONSENT, STOP_2)
    assert witness.stop_for_consent(CONSENT) == last
    assert _publish(witness, CONSENT, STOP_2) == last
    assert witness.list_stops(after_sequence=0, limit=10) == (first, *ended, last)
    assert witness.checkpoint_at(3) == ended[1].checkpoint == last.previous_checkpoint
    assert _replay(witness, store_path, clock, max_stops=2) == ReplayResult(2, False)
    assert _retain_ref_2(store_path, witness, clock) == "store_behind_authority"
    assert _replay(witness, store_path, clock, max_stops=2) == ReplayResult(2, True)
    assert _data_state(store_path) == ([(4, last.digest)], [(REF_1, "unlinked", clock.now_ms),
                                      (REF_2, "consent_expired", clock.now_ms)], [(CONSENT, clock.now_ms)], (1, 0))


def test_older_store_missing_ended_reference_cannot_reuse_its_id(witness, store_path, clock):
    witness.publish_reference_ends(((REF_2, "erased"),), expected_head=witness.head())
    assert _replay(witness, store_path, clock) == ReplayResult(1, True)
    assert _retain_ref_2(store_path, witness, clock) == "reference_ended"
    assert _row_counts(store_path) == (1, 1)


def test_rebuilding_from_nothing_requires_replay_before_reusing_any_id(witness, store_dir, clock):
    genesis = witness.head()
    witness.publish_reference_ends(((REF_2, "erased"),), expected_head=genesis)
    rebuilt = store_dir / "new-empty.sqlite3"
    initialize_reference_store(rebuilt, store_id=STORE_ID, trusted_source=witness, clock_ms=clock)
    with _open(rebuilt, witness, clock) as store:
        assert store.applied_checkpoint() == genesis
    assert _retain_ref_2(rebuilt, witness, clock) == "store_behind_authority"
    assert _replay(witness, rebuilt, clock) == ReplayResult(1, True)
    _raw(rebuilt, "INSERT INTO vrs_consents VALUES (?, ?, ?, ?, NULL)",
         (CONSENT, PERSON, f"{PURPOSE_RETAIN_REFERENCE},{PURPOSE_SUGGEST_FOR_HUMAN_REVIEW}", CONSENT_EXPIRES_MS))
    assert _retain_ref_2(rebuilt, witness, clock) == "reference_ended"


def test_existing_connection_sees_extension_and_refuses_its_removal_even_with_newer_consent_head(
    witness, witness_dir, witness_file, store_path, clock
):
    with _reopen(witness_dir, store_path, clock) as writer:
        writer.publish_reference_ends(((REF_1, "erased"),), expected_head=writer.head())
        last = _publish(writer)
    assert witness.head() == last.checkpoint
    _raw(witness_file, "DROP TRIGGER wtn_stops_unique_sequence")
    _raw(witness_file, "DROP TABLE wtn_reference_ends")
    with pytest.raises(WitnessError):
        witness.head()


def test_reference_ends_share_capacity_and_sequence_numbers_with_consents(
    witness, witness_file, monkeypatch
):
    monkeypatch.setattr(witness_module, "MAX_WITNESS_STOPS", 2)
    first = _publish(witness)
    with pytest.raises(WitnessError, match="maximum"):
        witness.publish_reference_ends(((REF_1, "erased"), (REF_2, "unlinked")), expected_head=first.checkpoint)
    assert witness.head() == first.checkpoint
    stop, = witness.publish_reference_ends(((REF_1, "erased"),), expected_head=first.checkpoint)
    with pytest.raises(WitnessError, match="maximum"):
        _publish(witness, OTHER_CONSENT, STOP_2)
    with pytest.raises(sqlite3.IntegrityError, match="duplicate witness sequence"):
        _raw(witness_file, "INSERT INTO wtn_stops VALUES (2, ?, 'consent_revoked', ?, ?, ?, ?)",
             (STOP_2, OTHER_CONSENT, NOW_MS, "1" * 64, "2" * 64))
    with pytest.raises(sqlite3.IntegrityError, match="duplicate witness sequence"):
        _raw(witness_file, "INSERT INTO wtn_reference_ends VALUES (1, ?, 'erased', ?, ?, ?)",
             (REF_2, NOW_MS, "1" * 64, "2" * 64))
    assert witness.head() == stop.checkpoint


def test_ending_transaction_rolls_back_both_deletion_and_checkpoint(witness, store_path, clock):
    stop, = witness.publish_reference_ends(((REF_1, "reassigned"),), expected_head=witness.head())
    before = _data_state(store_path)
    _raw(store_path, "CREATE TRIGGER testonly_interrupt BEFORE UPDATE ON vrs_applied_checkpoint"
                     " BEGIN SELECT RAISE(ABORT, 'testonly interruption'); END")
    with pytest.raises(sqlite3.DatabaseError, match="testonly interruption"):
        _replay(witness, store_path, clock)
    assert _data_state(store_path) == before
    _raw(store_path, "DROP TRIGGER testonly_interrupt")
    with _open(store_path, witness, clock) as store:
        with pytest.raises(StopNotApplicable):
            store.apply_reference_end(replace(stop, reason="consent_revoked"))
        assert store.apply_reference_end(stop)
        assert not store.apply_reference_end(stop)
    assert _row_counts(store_path) == (1, 0)


@pytest.mark.parametrize("entries", [
    (), (("bad-id", "erased"),), ((REF_1, "consent_revoked"),), ((REF_1, "uncertain"),),
    ((REF_1, "unlinked"), (REF_1, "reassigned")), ((REF_1,),),
    tuple((f"vrr_{n:032x}", "erased") for n in range(501)),
])
def test_invalid_or_oversized_ends_do_not_upgrade_legacy_schema(witness, witness_file, entries):
    head = witness.head()
    with pytest.raises(ValueError):
        witness.publish_reference_ends(entries, expected_head=head)
    assert witness.head() == head
    assert not _raw(witness_file, "SELECT name FROM sqlite_master WHERE name = 'wtn_reference_ends'")


def test_competing_publication_or_repeated_reference_cannot_partially_append(witness, witness_file, clock):
    genesis = witness.head()
    _publish(witness, OTHER_CONSENT)
    with pytest.raises(StaleWitnessHead):
        witness.publish_reference_ends(((REF_1, "erased"),), expected_head=genesis)
    head = witness.head()
    clock.now_ms -= 1
    with pytest.raises(WitnessClockError):
        witness.publish_reference_ends(((REF_1, "erased"),), expected_head=head)
    assert not _raw(witness_file, "SELECT name FROM sqlite_master WHERE name = 'wtn_reference_ends'")
    clock.now_ms += 1
    witness.publish_reference_ends(((REF_2, "erased"),), expected_head=head)
    before = witness.head()
    with pytest.raises(WitnessError):
        witness.publish_reference_ends(((REF_1, "erased"), (REF_2, "unlinked")), expected_head=before)
    assert witness.head() == before
    assert _raw(witness_file, "SELECT reference_id FROM wtn_reference_ends") == [(REF_2,)]


def test_extended_schema_must_be_intact_and_rows_immutable(witness, witness_file, witness_dir, store_path, clock):
    witness.publish_reference_ends(((REF_1, "audio_expired"),), expected_head=witness.head())
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        _raw(witness_file, "DELETE FROM wtn_reference_ends")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        _raw(witness_file, "UPDATE wtn_reference_ends SET reason = 'erased'")
    trigger, = _raw(witness_file, "SELECT sql FROM sqlite_master WHERE name = 'wtn_reference_ends_no_update'")
    _raw(witness_file, "DROP TRIGGER wtn_reference_ends_no_update")
    with pytest.raises(WitnessError):
        witness.head()
    _raw(witness_file, "UPDATE wtn_reference_ends SET reason = 'erased'")
    _raw(witness_file, trigger[0])
    with pytest.raises(WitnessError):
        _reopen(witness_dir, store_path, clock)


# --- publish first, then apply in one store transaction ----------------------------------------------------------

def test_publish_then_replay_revokes_in_one_store_transaction(witness, store_path, clock, monkeypatch):
    record = _revoke(witness, store_path, clock)

    assert (record.sequence, record.consent_id, record.published_at_ms) == (1, CONSENT, clock.now_ms)
    assert _data_state(store_path) == _revoked_state(record)
    _assert_denied_without_envelope_access(_match(store_path, witness, clock, monkeypatch), "reference_ended")
    assert _replay(witness, store_path, clock) == ReplayResult(applied=0, caught_up=True)
    assert _data_state(store_path) == _revoked_state(record)


def test_committed_stop_is_read_back_after_a_restart(witness, witness_dir, store_path, clock):
    record = _revoke(witness, store_path, clock)
    witness.close()

    with _reopen(witness_dir, store_path, clock) as restarted:
        assert restarted.list_stops(after_sequence=0, limit=10) == (record,)
        assert restarted.stop_for_consent(CONSENT) == record
        assert restarted.stop_for_consent(OTHER_CONSENT) is None
        assert restarted.read_stamp(STORE_ID) == TrustedCheckpointStamp(STORE_ID, record.checkpoint, clock.now_ms)


# --- recovery from publication before apply -----------------------------------------------------------------------

def test_publication_before_apply_fails_closed_until_replay(witness, witness_dir, store_path, clock, monkeypatch):
    before = _data_state(store_path)
    record = _publish(witness)  # the process stops here, before any store write
    witness.close()
    assert _data_state(store_path) == before

    with _reopen(witness_dir, store_path, clock) as restarted:
        _assert_denied_without_envelope_access(_match(store_path, restarted, clock, monkeypatch),
                                               "store_behind_authority")
        assert _retain_ref_2(store_path, restarted, clock) == "store_behind_authority"

        assert _replay(restarted, store_path, clock) == ReplayResult(applied=1, caught_up=True)
        assert _data_state(store_path) == _revoked_state(record)
        _assert_denied_without_envelope_access(_match(store_path, restarted, clock, monkeypatch), "reference_ended")
        assert _retain_ref_2(store_path, restarted, clock) == "reuse_consent_revoked"


def test_interrupted_store_apply_rolls_back_and_replay_converges(witness, store_path, clock):
    record = _publish(witness)
    before = _data_state(store_path)
    # TEST-ONLY trigger: the last statement of the apply transaction fails, as a crash before COMMIT would.
    _raw(store_path, "CREATE TRIGGER testonly_interrupt BEFORE UPDATE ON vrs_applied_checkpoint"
                     " BEGIN SELECT RAISE(ABORT, 'testonly interruption'); END")

    with pytest.raises(sqlite3.DatabaseError, match="testonly interruption"):
        _replay(witness, store_path, clock)
    assert _data_state(store_path) == before  # tombstones, revocation and deletion were rolled back too

    _raw(store_path, "DROP TRIGGER testonly_interrupt")
    assert _replay(witness, store_path, clock) == ReplayResult(applied=1, caught_up=True)
    assert _data_state(store_path) == _revoked_state(record)


def test_publication_interrupted_before_commit_writes_nothing(witness, clock):
    genesis = witness.head()
    real_now = clock.now_ms

    def stopping_clock() -> int:
        raise SimulatedProcessStop

    witness._clock_ms = stopping_clock
    with pytest.raises(SimulatedProcessStop):
        _publish(witness)
    assert witness.head() == genesis and witness.list_stops(after_sequence=0, limit=1) == ()

    witness._clock_ms = clock  # the same handle is usable afterwards: no transaction was left open
    assert _publish(witness).published_at_ms == real_now


# --- restores ---------------------------------------------------------------------------------------------------

def test_store_restored_from_backup_is_refused_until_replay(witness, store_path, clock, monkeypatch, tmp_path):
    backup = tmp_path / "testonly-store-backup.sqlite3"
    _copy_db(store_path, backup)
    record = _revoke(witness, store_path, clock)

    _copy_db(backup, store_path)

    assert _row_counts(store_path) == (1, 1)  # the restored file holds the old envelope again ...
    _assert_denied_without_envelope_access(_match(store_path, witness, clock, monkeypatch), "store_behind_authority")
    assert _retain_ref_2(store_path, witness, clock) == "store_behind_authority"
    assert _replay(witness, store_path, clock).applied == 1  # ... until the stop is replayed onto it
    assert _data_state(store_path) == _revoked_state(record)


def test_store_and_recording_archive_restored_together_cannot_re_enable_the_reference(
    witness, witness_file, store_path, clock, monkeypatch, tmp_path
):
    archive = _private_dir(tmp_path / "recording-archive-domain") / "testonly-archive.sqlite3"
    _raw(archive, "CREATE TABLE recordings (recording_id TEXT PRIMARY KEY)")  # a dummy, not the Agentch schema
    _raw(archive, "INSERT INTO recordings VALUES (?)", (ARCHIVED_RECORDING,))
    backups = {path: tmp_path / f"testonly-backup-{path.name}" for path in (store_path, archive)}
    for path, backup in backups.items():
        _copy_db(path, backup)
    record = _revoke(witness, store_path, clock)
    _raw(archive, "DELETE FROM recordings")
    witness_bytes = witness_file.read_bytes()

    for path, backup in backups.items():  # one backup domain: store and archive come back together
        _copy_db(backup, path)

    assert witness_file.read_bytes() == witness_bytes  # the witness lives outside that domain
    assert _raw(archive, "SELECT recording_id FROM recordings") == [(ARCHIVED_RECORDING,)]
    _assert_denied_without_envelope_access(_match(store_path, witness, clock, monkeypatch), "store_behind_authority")
    assert _retain_ref_2(store_path, witness, clock) == "store_behind_authority"
    assert _replay(witness, store_path, clock).applied == 1
    assert _retain_ref_2(store_path, witness, clock) == "reuse_consent_revoked"
    _assert_denied_without_envelope_access(_match(store_path, witness, clock, monkeypatch), "reference_ended")
    # A store recreated from nothing has no consent rows; provisioning must ask the witness first.
    assert witness.stop_for_consent(CONSENT) == record


def test_witness_restored_alone_is_refused_and_never_adopts_the_store(witness, witness_dir, witness_file, store_path,
                                                                    clock, monkeypatch, tmp_path):
    genesis = witness.head()
    backup = tmp_path / "testonly-witness-backup.sqlite3"
    _copy_db(witness_file, backup)
    _revoke(witness, store_path, clock)
    witness.close()

    _copy_db(backup, witness_file)

    with _reopen(witness_dir, store_path, clock) as restored:
        _assert_denied_without_envelope_access(_match(store_path, restored, clock, monkeypatch), "checkpoint_mismatch")
        with pytest.raises(ReplayRefused):
            _replay(restored, store_path, clock)
        assert restored.head() == genesis  # the newer store checkpoint is not adopted


def test_open_handle_refuses_a_witness_that_moved_backwards(witness, witness_file, store_path, clock, monkeypatch,
                                                            tmp_path):
    backup = tmp_path / "testonly-witness-backup.sqlite3"
    _copy_db(witness_file, backup)
    _publish(witness)

    _copy_db(backup, witness_file)  # restored under the open handle

    with pytest.raises(WitnessError, match="moved backwards"):
        witness.head()
    with pytest.raises(WitnessError):
        witness.read_stamp(STORE_ID)
    _assert_denied_without_envelope_access(_match(store_path, witness, clock, monkeypatch),
                                           "trusted_stamp_unavailable")


def test_reinitialized_witness_is_refused_by_the_store(witness, witness_dir, witness_file, store_path, clock,
                                                       monkeypatch):
    witness.close()
    witness_file.unlink()
    clock.now_ms -= 1_000  # even with the same store id and time, the random nonce gives a new genesis
    initialize_revocation_witness(witness_dir, store_id=STORE_ID, store_path=store_path, clock_ms=clock)

    with _reopen(witness_dir, store_path, clock) as replacement:
        _assert_denied_without_envelope_access(_match(store_path, replacement, clock, monkeypatch),
                                               "checkpoint_mismatch")
        with pytest.raises(ReplayRefused):
            _replay(replacement, store_path, clock)


def test_boundary_restoring_the_witness_and_the_store_together_is_not_detected(
    witness, witness_dir, witness_file, store_path, clock, monkeypatch, tmp_path
):
    backups = {path: tmp_path / f"testonly-backup-{path.name}" for path in (store_path, witness_file)}
    for path, backup in backups.items():
        _copy_db(path, backup)
    _revoke(witness, store_path, clock)
    witness.close()

    for path, backup in backups.items():
        _copy_db(backup, path)

    with _reopen(witness_dir, store_path, clock) as restored:
        result, selected_envelope, decrypted = _match(store_path, restored, clock, monkeypatch)
    # BOUNDARY: the restored pair agrees with itself, so the dummy payload opens again. Preventing this is the
    # operator's job: the witness directory is never backed up or restored with the store.
    assert (result.decision.allowed, result.payload, selected_envelope, decrypted) == (True, PAYLOAD, True, True)


# --- duplicate, conflicting and stale publications --------------------------------------------------------------

def test_duplicate_publication_returns_the_committed_stop(witness):
    genesis = witness.head()
    first = _publish(witness)

    retried = witness.publish_consent_revocation(stop_id=STOP_1, consent_id=CONSENT, expected_head=genesis)

    assert retried == first
    assert witness.list_stops(after_sequence=0, limit=10) == (first,)


def test_conflicting_stops_are_refused_without_writing(witness):
    first = _publish(witness)

    with pytest.raises(StopConflict) as same_stop_id:
        _publish(witness, consent_id=OTHER_CONSENT, stop_id=STOP_1)
    with pytest.raises(StopConflict) as same_consent:
        _publish(witness, consent_id=CONSENT, stop_id=STOP_2)

    assert same_stop_id.value.existing == first and same_consent.value.existing == first
    assert witness.head() == first.checkpoint


def test_stale_expected_head_is_refused_and_the_current_head_is_reported(witness, witness_dir, store_path, clock):
    genesis = witness.head()
    with _reopen(witness_dir, store_path, clock) as second_writer:
        first = _publish(witness)

        with pytest.raises(StaleWitnessHead) as stale:
            second_writer.publish_consent_revocation(stop_id=STOP_2, consent_id=OTHER_CONSENT,
                                                     expected_head=genesis)
        assert stale.value.head == first.checkpoint
        second = second_writer.publish_consent_revocation(stop_id=STOP_2, consent_id=OTHER_CONSENT,
                                                          expected_head=stale.value.head)

    assert second.previous_checkpoint == first.checkpoint
    assert witness.list_stops(after_sequence=0, limit=10) == (first, second)


def test_locked_witness_refuses_publication_within_the_busy_timeout(witness, witness_dir, witness_file, store_path,
                                                                    clock):
    with _reopen(witness_dir, store_path, clock, busy_timeout_ms=50) as writer:
        with closing(sqlite3.connect(witness_file, isolation_level=None)) as other_writer:
            other_writer.execute("BEGIN IMMEDIATE")
            with pytest.raises(WitnessError, match="locked"):
                _publish(writer)
            other_writer.execute("ROLLBACK")
        assert writer.head().sequence == 0
        assert _publish(writer).sequence == 1


# --- time ----------------------------------------------------------------------------------------------------------

def test_clock_earlier_than_the_latest_stop_is_refused(witness, store_path, clock, monkeypatch):
    first = _revoke(witness, store_path, clock)
    clock.now_ms = first.published_at_ms - 1

    with pytest.raises(WitnessClockError):
        _publish(witness, consent_id=OTHER_CONSENT, stop_id=STOP_2)
    with pytest.raises(WitnessClockError):
        witness.read_stamp(STORE_ID)
    _assert_denied_without_envelope_access(_match(store_path, witness, clock, monkeypatch),
                                           "trusted_stamp_unavailable")
    assert witness.head() == first.checkpoint


# --- bounded reads and replay -----------------------------------------------------------------------------------

def test_replay_is_bounded_and_resumes_in_chain_order(witness, store_path, clock):
    records = [_publish(witness, consent, stop) for consent, stop in
               ((OTHER_CONSENT, STOP_1), (CONSENT, STOP_2), (THIRD_CONSENT, STOP_3))]

    assert witness.list_stops(after_sequence=1, limit=1) == (records[1],)
    assert _replay(witness, store_path, clock, max_stops=2) == ReplayResult(applied=2, caught_up=False)
    assert _replay(witness, store_path, clock, max_stops=2) == ReplayResult(applied=1, caught_up=True)
    assert _replay(witness, store_path, clock, max_stops=2) == ReplayResult(applied=0, caught_up=True)
    assert _raw(store_path, "SELECT sequence, digest FROM vrs_applied_checkpoint") == [
        (records[2].sequence, records[2].digest)]
    assert _raw(store_path, "SELECT reference_id, ended_at_ms FROM vrs_tombstones") == [
        (REF_1, records[1].published_at_ms)]


@pytest.mark.parametrize("arguments", [{"after_sequence": 0, "limit": 0},
                                       {"after_sequence": 0, "limit": MAX_STOPS_PER_READ + 1},
                                       {"after_sequence": -1, "limit": 1},
                                       {"after_sequence": 1, "limit": 1}],
                         ids=["zero-limit", "over-limit", "negative-after", "beyond-head"])
def test_list_stops_refuses_unbounded_or_impossible_reads(witness, arguments):
    with pytest.raises(ValueError):
        witness.list_stops(**arguments)


def test_store_apply_refuses_a_missing_predecessor_or_a_malformed_stop(witness, store_path, clock):
    first = _publish(witness)
    second = _publish(witness, consent_id=OTHER_CONSENT, stop_id=STOP_2)
    before = _data_state(store_path)

    with _open(store_path, witness, clock) as store:
        with pytest.raises(StopNotApplicable):
            store.apply_consent_revocation(second.store_stop())  # its predecessor is not applied
        assert _data_state(store_path) == before
        for malformed in (replace(first.store_stop(), consent_id="vrc_bad"),
                          replace(first.store_stop(), checkpoint=LedgerCheckpoint(2, first.digest))):
            with pytest.raises(StopNotApplicable):
                store.apply_consent_revocation(malformed)
        assert _data_state(store_path) == before

        assert store.apply_consent_revocation(first.store_stop())
        assert store.apply_consent_revocation(second.store_stop())
        assert not store.apply_consent_revocation(second.store_stop())  # exactly this stop again: no change
        with pytest.raises(StopNotApplicable):
            store.apply_consent_revocation(first.store_stop())  # never re-applied out of order


def test_replay_refuses_a_store_checkpoint_off_the_chain_or_another_store(witness, store_path, store_dir, clock):
    _publish(witness)
    _raw(store_path, "UPDATE vrs_applied_checkpoint SET digest = ?", ("f" * 64,))
    before = _data_state(store_path)

    with pytest.raises(ReplayRefused):
        _replay(witness, store_path, clock)
    assert _data_state(store_path) == before

    other_path = store_dir / "testonly-other-store.sqlite3"
    other_source = FakeTrustedSource(clock)
    other_source.store_id = OTHER_STORE_ID
    initialize_reference_store(other_path, store_id=OTHER_STORE_ID, trusted_source=other_source, clock_ms=clock)
    with open_reference_store(other_path, store_id=OTHER_STORE_ID, trusted_source=other_source,
                              clock_ms=clock) as other:
        with pytest.raises(ReplayRefused):
            replay_stops(witness, other)
    with pytest.raises(WitnessError):
        witness.read_stamp(OTHER_STORE_ID)


# --- explicit initialization; open never creates or repairs -------------------------------------------------------

def _initialized(witness_dir: Path, store_path: Path, clock: FakeClock) -> None:
    initialize_revocation_witness(witness_dir, store_id=STORE_ID, store_path=store_path, clock_ms=clock)


def _with_one_stop(witness_dir: Path, store_path: Path, clock: FakeClock) -> None:
    _initialized(witness_dir, store_path, clock)
    with _reopen(witness_dir, store_path, clock) as opened:
        _publish(opened)


def _schema_sql(name: str) -> str:
    return next(sql for _, object_name, sql in witness_module._SCHEMA_OBJECTS if object_name == name)


def _missing(witness_dir, store_path, clock) -> None:
    pass


def _not_sqlite(witness_dir, store_path, clock) -> None:
    (witness_dir / WITNESS_FILENAME).write_bytes(b"TEST-ONLY-NOT-A-DATABASE")


def _foreign(witness_dir, store_path, clock) -> None:
    _raw(witness_dir / WITNESS_FILENAME, "CREATE TABLE recordings (id TEXT)")


def _other_store(witness_dir, store_path, clock) -> None:
    initialize_revocation_witness(witness_dir, store_id=OTHER_STORE_ID, store_path=store_path, clock_ms=clock)


def _broken_link(witness_dir, store_path, clock) -> None:
    _initialized(witness_dir, store_path, clock)
    _raw(witness_dir / WITNESS_FILENAME, "INSERT INTO wtn_stops VALUES (1, ?, 'consent_revoked', ?, ?, ?, ?)",
         (STOP_1, CONSENT, NOW_MS, "0" * 64, "0" * 64))  # the previous digest is not the genesis


def _tampered_stop(witness_dir, store_path, clock) -> None:
    _with_one_stop(witness_dir, store_path, clock)
    path = witness_dir / WITNESS_FILENAME
    _raw(path, "DROP TRIGGER wtn_stops_no_update")
    _raw(path, "UPDATE wtn_stops SET consent_id = ?", (OTHER_CONSENT,))
    _raw(path, _schema_sql("wtn_stops_no_update"))  # the schema looks intact again; the digest does not match


def _dropped_trigger(witness_dir, store_path, clock) -> None:
    _initialized(witness_dir, store_path, clock)
    _raw(witness_dir / WITNESS_FILENAME, "DROP TRIGGER wtn_stops_no_delete")


def _rewritten_trigger(witness_dir, store_path, clock) -> None:
    _initialized(witness_dir, store_path, clock)
    path = witness_dir / WITNESS_FILENAME
    _raw(path, "DROP TRIGGER wtn_stops_no_delete")
    _raw(path, "CREATE TRIGGER wtn_stops_no_delete BEFORE DELETE ON wtn_stops BEGIN SELECT 1; END")


def _truncated(witness_dir, store_path, clock) -> None:
    _with_one_stop(witness_dir, store_path, clock)
    path = witness_dir / WITNESS_FILENAME
    path.write_bytes(path.read_bytes()[:4096])  # a partial copy: only the first page survives


def _header_only(witness_dir, store_path, clock) -> None:
    _with_one_stop(witness_dir, store_path, clock)
    path = witness_dir / WITNESS_FILENAME
    path.write_bytes(path.read_bytes()[:100])


@pytest.mark.parametrize("prepare", [_missing, _not_sqlite, _foreign, _other_store, _broken_link, _tampered_stop,
                                     _dropped_trigger, _rewritten_trigger, _truncated, _header_only],
                         ids=["missing", "not-sqlite", "foreign", "other-store", "broken-link", "tampered-stop",
                              "dropped-trigger", "rewritten-trigger", "truncated", "header-only"])
def test_unusable_witness_is_refused_and_left_as_is(witness_dir, witness_file, store_path, clock, prepare):
    prepare(witness_dir, store_path, clock)
    before = witness_file.read_bytes() if witness_file.exists() else None

    with pytest.raises(WitnessError):
        _reopen(witness_dir, store_path, clock)

    assert (witness_file.read_bytes() if witness_file.exists() else None) == before


def test_witness_in_wal_mode_is_refused(witness_dir, witness_file, store_path, clock):
    _initialized(witness_dir, store_path, clock)
    _raw(witness_file, "PRAGMA journal_mode = WAL")

    with pytest.raises(WitnessError, match="rollback journal"):
        _reopen(witness_dir, store_path, clock)


def test_initialization_is_explicit_and_happens_once(witness_dir, witness_file, store_path, clock):
    with pytest.raises(WitnessError):
        _reopen(witness_dir, store_path, clock)
    assert not witness_file.exists()  # open never creates

    _initialized(witness_dir, store_path, clock)
    before = witness_file.read_bytes()
    with pytest.raises(WitnessError, match="only once"):
        _initialized(witness_dir, store_path, clock)
    assert witness_file.read_bytes() == before


def _relative(tmp_path, store_dir, witness_dir):
    return Path("witness-domain"), store_dir


def _missing_dir(tmp_path, store_dir, witness_dir):
    return tmp_path / "absent-witness-domain", store_dir


def _symlinked_dir(tmp_path, store_dir, witness_dir):
    alias = tmp_path / "witness-alias"
    alias.symlink_to(witness_dir, target_is_directory=True)
    return alias, store_dir


def _group_writable(tmp_path, store_dir, witness_dir):
    witness_dir.chmod(0o770)
    return witness_dir, store_dir


def _same_dir(tmp_path, store_dir, witness_dir):
    return store_dir, store_dir


def _inside_store_dir(tmp_path, store_dir, witness_dir):
    return _private_dir(store_dir / "witness"), store_dir


def _store_inside_witness_dir(tmp_path, store_dir, witness_dir):
    return witness_dir, _private_dir(witness_dir / "store")


def _symlinked_file(tmp_path, store_dir, witness_dir):
    target = tmp_path / "testonly-elsewhere.sqlite3"
    target.write_bytes(b"")
    (witness_dir / WITNESS_FILENAME).symlink_to(target)
    return witness_dir, store_dir


@pytest.mark.parametrize("layout", [_relative, _missing_dir, _symlinked_dir, _group_writable, _same_dir,
                                    _inside_store_dir, _store_inside_witness_dir, _symlinked_file],
                         ids=["relative", "missing-dir", "symlinked-dir", "group-writable", "same-dir",
                              "inside-store-dir", "store-inside-witness-dir", "symlinked-file"])
def test_witness_directory_must_be_separate_private_and_real(tmp_path, store_dir, witness_dir, clock, layout):
    chosen_dir, chosen_store_dir = layout(tmp_path, store_dir, witness_dir)
    chosen_store = chosen_store_dir / "testonly-voice-reference-store.sqlite3"
    created_before = sorted(str(path) for path in tmp_path.rglob("*"))

    with pytest.raises(WitnessError):
        initialize_revocation_witness(chosen_dir, store_id=STORE_ID, store_path=chosen_store, clock_ms=clock)
    with pytest.raises(WitnessError):
        open_revocation_witness(chosen_dir, store_id=STORE_ID, store_path=chosen_store, clock_ms=clock)

    assert sorted(str(path) for path in tmp_path.rglob("*")) == created_before


def test_committed_stops_and_identity_cannot_be_updated_or_deleted(witness, witness_file):
    record = _publish(witness)

    for statement, message in (("UPDATE wtn_stops SET consent_id = consent_id", "append-only"),
                               ("DELETE FROM wtn_stops", "append-only"),
                               ("UPDATE wtn_meta SET store_id = store_id", "immutable"),
                               ("DELETE FROM wtn_meta", "immutable")):
        with pytest.raises(sqlite3.DatabaseError, match=message):
            _raw(witness_file, statement)

    assert witness.list_stops(after_sequence=0, limit=10) == (record,)


@pytest.mark.parametrize("arguments", [{"stop_id": "vst_bad"}, {"consent_id": "vrc_bad"},
                                       {"expected_head": LedgerCheckpoint(0, "not-a-digest")}],
                         ids=["stop-id", "consent-id", "expected-head"])
def test_malformed_publication_input_is_refused_before_any_write(witness, arguments):
    genesis = witness.head()

    with pytest.raises(ValueError):
        witness.publish_consent_revocation(**{"stop_id": STOP_1, "consent_id": CONSENT, "expected_head": genesis,
                                              **arguments})

    assert witness.head() == genesis


def test_replay_does_not_report_caught_up_if_a_stop_arrives_during_the_batch(witness, store_path, clock, monkeypatch):
    _publish(witness, OTHER_CONSENT, STOP_1)
    original = witness.list_stops

    def publish_after_listing(**kwargs):
        batch = original(**kwargs)
        _publish(witness, CONSENT, STOP_2)
        return batch

    with monkeypatch.context() as patch:
        patch.setattr(witness, "list_stops", publish_after_listing)
        assert _replay(witness, store_path, clock, max_stops=1) == ReplayResult(applied=1, caught_up=False)
    assert _replay(witness, store_path, clock) == ReplayResult(applied=1, caught_up=True)


@pytest.mark.parametrize("unsafe", ["group-writable", "hardlink"])
def test_witness_file_must_remain_owner_controlled(witness, witness_dir, witness_file, store_path, clock,
                                                   tmp_path, unsafe):
    if unsafe == "group-writable":
        witness_file.chmod(0o660)
    else:
        (tmp_path / "second-link").hardlink_to(witness_file)
    with pytest.raises(WitnessError, match="owner-controlled"):
        _reopen(witness_dir, store_path, clock)
