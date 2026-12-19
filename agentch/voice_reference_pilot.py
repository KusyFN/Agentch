"""Default-off local operator pilot for retained voice references (Issue #66).

Only ``agentch voice-reference-pilot`` (agentch/cli.py) imports this module. The worker, API, MCP server and
schedulers do not, and it adds no route, schema, background job or assignment. It connects the existing library
gates into operator steps on one host; it does not re-implement any policy:

* ``initialize``: creates the three private directories named in the pilot config if needed, optionally a new key
  file, then the revocation witness (``agentch.voice_reference_revocation_witness``) and the encrypted reference
  store (``agentch.voice_reference_store``), in that order.
* ``authorize_retention``: registers one retention consent (consent B) with
  :meth:`ReferenceStore.register_consent`, only after the operator named one exact intent twice and that intent is
  usable now and belongs to the named person. ``subject_consented`` must be exactly True.
* ``enroll``: :func:`agentch.voice_reference_enrollment.enroll_reference` for one named, confirmed intent.
* ``revoke_consent``: publishes one ``consent_revoked`` stop to the witness, then replays it into the store.
* ``purge_references``: previews or applies individual expirations and explicit source ends, without a key.
* ``replay``: applies every witness stop the store lacks (after a restart or a restore of the store).
* ``candidate``: read-only. Embeds one attested query span (``agentch.voice_query_span``) and runs
  :func:`agentch.voice_speaker_candidate.propose_speaker_candidate` with the archive-checked store source.
* ``chunk_hint_candidate``: read-only. The same for one span under one exact chunk-local provider speaker hint of
  the opt-in diarized cloud mode (``agentch.voice_chunk_hint_span``), with
  :func:`agentch.voice_speaker_candidate.propose_chunk_hint_candidate`.

Gates
-----
Every step needs a pilot config (JSON, schema :data:`CONFIG_FORMAT`) that the current user owns and nobody else can
write. ``initialize``, ``authorize_retention``, ``enroll``, ``candidate`` and ``chunk_hint_candidate`` also need
``"enabled": true`` in that config AND ``AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED`` on; otherwise they refuse before
touching any file.
``revoke_consent``, ``purge_references`` and ``replay`` work with both switches off.

The config must name the archive data directory of the running settings (``archive_data_dir``), so a config can never
be used against another archive. The store directory, the witness directory, the key file's directory and the
archive data directory must be absolute, free of symbolic links, and pairwise disjoint (none inside another): the
witness is a separate restore domain, and the key is never backed up with the store it opens.

Key handling
------------
The 32-byte AES key is read only from ``key_file``: a regular file with one link, owned by the current user, with no
group or other permission bits, in a directory with the same restrictions. It is never accepted from argv or the
environment, and no result, message or log carries it. Python cannot wipe it from memory after use.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentch import voice_reference_intents as intents
from agentch.config import Settings
from agentch.db import SCHEMA_VERSION, connect_existing, connect_readonly, read_snapshot
from agentch.diarizer_sherpa import SherpaOnnxOptions, build_sherpa_onnx_diarizer
from agentch.people import PERSON_ID_PATTERN
from agentch.timeutil import Clock, to_ms, utc_now
from agentch.voice_chunk_hint_span import SUCCEEDED as HINT_SUCCEEDED
from agentch.voice_chunk_hint_span import ChunkHintSpan, chunk_hint_binding_is_current, derive_chunk_hint_embedding
from agentch.voice_embedding import DEFAULT_NAMESPACE, EmbeddingBackend, build_sherpa_embedding_backend
from agentch.voice_query_span import SUCCEEDED, QuerySpan, derive_query_embedding
from agentch.voice_recording_review import ReviewRequest, review_page
from agentch.voice_reference_archive_gate import archive_checked_reference_source
from agentch.voice_reference_eligibility import (
    CONSENT_ID_PATTERN,
    PURPOSE_RETAIN_REFERENCE,
    REFERENCE_ID_PATTERN,
    EndedReason,
    ReferenceBinding,
    ReuseConsent,
)
from agentch.voice_reference_enrollment import enroll_reference
from agentch.voice_reference_envelope import KEY_BYTES, KEY_ID_PATTERN
from agentch.voice_reference_revocation_witness import (
    MAX_STOPS_PER_READ,
    MAX_WITNESS_STOPS,
    STOP_ID_PATTERN,
    WITNESS_FILENAME,
    RevocationWitness,
    StaleWitnessHead,
    StopConflict,
    initialize_revocation_witness,
    open_revocation_witness,
    replay_stops,
)
from agentch.voice_reference_store import (
    REGISTRABLE_CONSENT_PURPOSES,
    STORE_ID_PATTERN,
    ReferenceStore,
    RetentionInventory,
    initialize_reference_store,
    open_reference_store,
)
from agentch.voice_screen import TurnDetector
from agentch.voice_speaker_candidate import (
    ChunkHintQuery,
    DiarizedSlotQuery,
    propose_chunk_hint_candidate,
    propose_speaker_candidate,
)

CONFIG_FORMAT = "agentch.voice-reference-pilot.v1"
STORE_FILENAME = "voice-reference-store.sqlite3"
MAX_CONFIG_BYTES = 16 * 1024
# Enough rounds to replay a full witness (MAX_WITNESS_STOPS) in batches of MAX_STOPS_PER_READ.
MAX_REPLAY_ROUNDS = MAX_WITNESS_STOPS // MAX_STOPS_PER_READ + 1
# A publication retries only when another writer moved the head in between; a small bound avoids spinning.
MAX_PUBLISH_ATTEMPTS = 3
_PRIVATE_BITS = stat.S_IRWXG | stat.S_IRWXO

_CONFIG_KEYS = frozenset({"format", "enabled", "archive_data_dir", "store_id", "store_dir", "witness_dir", "key_file",
                          "key_id", "embedding_model"})
_MODEL_KEYS = frozenset({"path", "sha256", "namespace"})
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class PilotRefused(Exception):
    """The pilot refused before or instead of an operation. ``code`` is fixed; the message holds no path or key."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class EmbeddingModelConfig:
    """The operator's local embedding model: an absolute ``.onnx`` path and its recorded SHA-256."""

    path: Path
    sha256: str
    namespace: str = DEFAULT_NAMESPACE


@dataclass(frozen=True)
class PilotConfig:
    enabled: bool
    archive_data_dir: Path
    store_id: str
    store_dir: Path
    witness_dir: Path
    key_file: Path
    key_id: str
    embedding_model: EmbeddingModelConfig | None

    @property
    def store_path(self) -> Path:
        return self.store_dir / STORE_FILENAME


BackendFactory = Callable[[EmbeddingModelConfig], EmbeddingBackend]


def build_default_backend(model: EmbeddingModelConfig) -> EmbeddingBackend:
    """The bounded local sherpa-onnx extractor; verifies the model file's SHA-256 before loading it."""
    return build_sherpa_embedding_backend(model.path, model.sha256, namespace=model.namespace)


def build_review_models(settings: Settings, model: EmbeddingModelConfig) -> tuple[EmbeddingBackend, TurnDetector]:
    """Use the configured local models, never a cloud speaker hint or an unverified fallback."""
    if settings.diarizer != "sherpa-onnx":
        raise PilotRefused("review_disabled", "review requires the local sherpa-onnx diarizer")
    options = SherpaOnnxOptions.from_settings(settings)
    if options.embedding_model != model.path or options.max_audio_seconds < 15:
        raise PilotRefused("review_config", "review needs the pilot embedding model and a diarizer limit of at least 15s")
    # Verify the configured fingerprint before the detector also opens the embedding file.
    backend = build_default_backend(model)
    return backend, build_sherpa_onnx_diarizer(options)


@dataclass(frozen=True)
class PilotDependencies:
    """What the CLI injects. Tests replace the clock and the backend factory; production uses the defaults."""

    clock: Clock = utc_now
    backend_factory: BackendFactory = field(default=build_default_backend)
    review_factory: Callable[[Settings, EmbeddingModelConfig], tuple[EmbeddingBackend, TurnDetector]] = build_review_models

    def clock_ms(self) -> int:
        return to_ms(self.clock())


# --- config --------------------------------------------------------------------------------------------------------


def load_pilot_config(path: Path, settings: Settings) -> PilotConfig:
    """Reads and validates the pilot config for the archive of ``settings``. Raises PilotRefused."""
    raw = _read_protected_file(Path(path), MAX_CONFIG_BYTES, what="pilot config")
    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise PilotRefused("config_invalid", "pilot config is not valid UTF-8 JSON") from None
    if not isinstance(document, dict) or set(document) - _CONFIG_KEYS:
        raise PilotRefused("config_invalid", f"pilot config must be an object with only the keys {sorted(_CONFIG_KEYS)}")
    if document.get("format") != CONFIG_FORMAT:
        raise PilotRefused("config_invalid", f"pilot config format must be {CONFIG_FORMAT!r}")
    enabled = document.get("enabled")
    if not isinstance(enabled, bool):
        raise PilotRefused("config_invalid", "pilot config 'enabled' must be true or false")
    config = PilotConfig(
        enabled=enabled,
        archive_data_dir=_config_path(document, "archive_data_dir"),
        store_id=_config_text(document, "store_id", STORE_ID_PATTERN),
        store_dir=_config_path(document, "store_dir"),
        witness_dir=_config_path(document, "witness_dir"),
        key_file=_config_path(document, "key_file"),
        key_id=_config_text(document, "key_id", KEY_ID_PATTERN),
        embedding_model=_model_config(document.get("embedding_model")),
    )
    if config.archive_data_dir != Path(os.path.realpath(settings.data_dir)):
        raise PilotRefused("config_other_archive", "pilot config belongs to another archive (archive_data_dir differs "
                                                   "from AGENTCH_DATA_DIR)")
    domains = {"archive_data_dir": config.archive_data_dir, "store_dir": config.store_dir,
               "witness_dir": config.witness_dir, "key_file directory": config.key_file.parent}
    names = list(domains)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            a, b = domains[first], domains[second]
            if a.is_relative_to(b) or b.is_relative_to(a):
                raise PilotRefused("config_unsafe_path", f"{first} and {second} must be separate directories, "
                                                         "neither inside the other")
    return config


def _config_path(document: dict[str, Any], name: str) -> Path:
    value = document.get(name)
    if not isinstance(value, str) or not value or "\x00" in value or not os.path.isabs(value):
        raise PilotRefused("config_invalid", f"pilot config {name!r} must be an absolute path")
    if os.path.realpath(value) != value:
        raise PilotRefused("config_unsafe_path", f"pilot config {name!r} must be normalized and contain no symbolic "
                                                 "link (write the resolved path)")
    return Path(value)


def _config_text(document: dict[str, Any], name: str, pattern: str) -> str:
    value = document.get(name)
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise PilotRefused("config_invalid", f"pilot config {name!r} must match {pattern}")
    return value


def _model_config(value: object) -> EmbeddingModelConfig | None:
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - _MODEL_KEYS or not {"path", "sha256"} <= set(value):
        raise PilotRefused("config_invalid", "pilot config 'embedding_model' must be an object with 'path', 'sha256' "
                                             "and optionally 'namespace'")
    path = _config_path(value, "path")
    sha256 = value["sha256"]
    if not isinstance(sha256, str) or not _SHA256_HEX.fullmatch(sha256):
        raise PilotRefused("config_invalid", "pilot config embedding_model 'sha256' must be 64 lowercase hex digits")
    namespace = value.get("namespace", DEFAULT_NAMESPACE)
    if not isinstance(namespace, str):
        raise PilotRefused("config_invalid", "pilot config embedding_model 'namespace' must be a string")
    return EmbeddingModelConfig(path, sha256, namespace)


def _require_enabled(config: PilotConfig, settings: Settings) -> None:
    if config.enabled is not True:
        raise PilotRefused("pilot_disabled", "the pilot config has \"enabled\": false; nothing was done")
    if settings.voice_reference_intents_enabled is not True:
        raise PilotRefused("pilot_disabled", "AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED is off; nothing was done")


def _require_model(config: PilotConfig) -> EmbeddingModelConfig:
    if config.embedding_model is None:
        raise PilotRefused("embedding_model_missing", "pilot config has no 'embedding_model'; enrollment and "
                                                      "candidates need the local extractor")
    return config.embedding_model


# --- files and keys --------------------------------------------------------------------------------------------------


def _require_private_dir(path: Path, what: str) -> None:
    """A real directory (not a link) owned by this user with no group or other permission bits."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        raise PilotRefused("unsafe_path", f"{what} does not exist; run 'init' first") from None
    if not stat.S_ISDIR(info.st_mode):
        raise PilotRefused("unsafe_path", f"{what} must be a real directory, not a symbolic link or file")
    if info.st_uid != os.getuid() or info.st_mode & _PRIVATE_BITS:
        raise PilotRefused("unsafe_path", f"{what} must be owned by this user with mode 0700")


def _ensure_private_dir(path: Path, what: str) -> None:
    """Creates ``path`` with mode 0700 if it is missing (its parent must exist), then requires it to be private."""
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    except FileNotFoundError:
        raise PilotRefused("unsafe_path", f"the parent directory of {what} does not exist") from None
    _require_private_dir(path, what)


def _read_protected_file(path: Path, max_bytes: int, *, what: str, secret: bool = False) -> bytes:
    """Reads a regular, single-link file owned by this user that nobody else can write (or, if secret, access)."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(path, flags)
    except OSError:
        raise PilotRefused("unsafe_path", f"{what} cannot be opened (missing, a symbolic link or unreadable)") from None
    try:
        info = os.fstat(fd)
        forbidden = _PRIVATE_BITS if secret else (stat.S_IWGRP | stat.S_IWOTH)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise PilotRefused("unsafe_path", f"{what} must be a regular file with one link")
        if info.st_uid != os.getuid() or info.st_mode & forbidden:
            raise PilotRefused("unsafe_path", f"{what} must be owned by this user and mode "
                                              f"{'0600' if secret else '0644 or stricter'}")
        if info.st_size > max_bytes:
            raise PilotRefused("unsafe_path", f"{what} is larger than {max_bytes} bytes")
        with os.fdopen(os.dup(fd), "rb") as file:
            data = file.read(max_bytes + 1)
    finally:
        os.close(fd)
    if len(data) > max_bytes:
        raise PilotRefused("unsafe_path", f"{what} is larger than {max_bytes} bytes")
    return data


def read_key_file(config: PilotConfig) -> bytes:
    """The 32-byte key from the protected key file. Raises PilotRefused with a message that never holds key bytes."""
    _require_private_dir(config.key_file.parent, "key directory")
    key = _read_protected_file(config.key_file, KEY_BYTES, what="key file", secret=True)
    if len(key) != KEY_BYTES:
        raise PilotRefused("key_invalid", f"key file must hold exactly {KEY_BYTES} raw bytes")
    return key


def _create_key_file(config: PilotConfig) -> None:
    """Writes a new random key with O_EXCL and mode 0600. Never overwrites; never echoes the key."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    try:
        fd = os.open(config.key_file, flags, 0o600)
    except FileExistsError:
        raise PilotRefused("key_exists", "key file already exists; run 'init' without --create-key") from None
    try:
        os.write(fd, os.urandom(KEY_BYTES))
        os.fsync(fd)
    finally:
        os.close(fd)
    _fsync_directory(config.key_file.parent)


def _fsync_directory(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _open_archive(settings: Settings, *, readonly: bool = False) -> sqlite3.Connection:
    """Open the existing archive without creating or migrating it."""
    try:
        info = os.lstat(settings.db_path)
    except FileNotFoundError:
        raise PilotRefused("archive_missing", "the archive database does not exist; the pilot never creates "
                                              "one") from None
    if not stat.S_ISREG(info.st_mode):
        raise PilotRefused("archive_missing", "the archive database is not a regular file")
    conn = connect_readonly(settings.db_path) if readonly else connect_existing(settings.db_path)
    try:
        row = conn.execute("SELECT version FROM schema_meta").fetchone()
    except BaseException:
        conn.close()
        raise
    if row is None or row[0] != SCHEMA_VERSION:
        conn.close()
        raise PilotRefused("archive_schema", "unexpected archive schema version")
    return conn


# --- handles ----------------------------------------------------------------------------------------------------------


def _open_witness(config: PilotConfig, deps: PilotDependencies) -> RevocationWitness:
    _require_private_dir(config.witness_dir, "witness directory")
    return open_revocation_witness(config.witness_dir, store_id=config.store_id, store_path=config.store_path,
                                   clock_ms=deps.clock_ms)


@contextmanager
def _open_store(config: PilotConfig, deps: PilotDependencies, *, replay: bool,
                ) -> Iterator[tuple[RevocationWitness, ReferenceStore]]:
    """The witness and the store that trusts it. ``replay`` first applies every stop the store lacks."""
    _require_private_dir(config.store_dir, "store directory")
    with _open_witness(config, deps) as witness:
        with open_reference_store(config.store_path, store_id=config.store_id, trusted_source=witness,
                                  clock_ms=deps.clock_ms) as store:
            if replay:
                _replay_all(witness, store)
            yield witness, store


def _replay_all(witness: RevocationWitness, store: ReferenceStore) -> int:
    applied = 0
    for _ in range(MAX_REPLAY_ROUNDS):
        result = replay_stops(witness, store)
        applied += result.applied
        if result.caught_up:
            return applied
    raise PilotRefused("replay_incomplete", "replay did not catch up with the witness; run 'replay' again")


# --- operations -------------------------------------------------------------------------------------------------------


def initialize(config: PilotConfig, settings: Settings, deps: PilotDependencies, *, create_key: bool) -> dict[str, Any]:
    """Creates the private directories, optionally the key, then the witness and the store. Never reuses a file."""
    _require_enabled(config, settings)
    with closing(_open_archive(settings)):
        pass  # the config must belong to an existing archive of the current schema
    if config.store_path.exists() or (config.witness_dir / WITNESS_FILENAME).exists():
        raise PilotRefused("already_initialized", "a store or witness already exists; 'init' never reuses one")
    _ensure_private_dir(config.store_dir, "store directory")
    _ensure_private_dir(config.witness_dir, "witness directory")
    _ensure_private_dir(config.key_file.parent, "key directory")
    if create_key:
        _create_key_file(config)
    read_key_file(config)  # fail now, not at the first enrollment, if the key file is unusable

    initialize_revocation_witness(config.witness_dir, store_id=config.store_id, store_path=config.store_path,
                                  clock_ms=deps.clock_ms)
    try:
        with _open_witness(config, deps) as witness:
            initialize_reference_store(config.store_path, store_id=config.store_id, trusted_source=witness,
                                       clock_ms=deps.clock_ms)
    except BaseException:
        # This call created the witness and nothing was published to it; leave no half-initialized pair.
        for leftover in (WITNESS_FILENAME, WITNESS_FILENAME + "-journal"):
            (config.witness_dir / leftover).unlink(missing_ok=True)
        raise
    return {"ok": True, "code": "initialized", "store_id": config.store_id, "key_created": create_key}


def authorize_retention(
    config: PilotConfig, settings: Settings, deps: PilotDependencies, *, consent_id: str, person_id: str,
    intent_id: str, confirm_intent_id: str, expires_at_ms: int, purposes: frozenset[str], subject_consented: bool,
) -> dict[str, Any]:
    """Registers consent B for ``person_id`` after checking the named, confirmed intent. Returns a fixed-code result.

    ``subject_consented`` is the operator's assertion that the subject agreed to ``purposes`` until
    ``expires_at_ms``; who agreed, when and how is recorded outside Agentch.
    """
    _require_enabled(config, settings)
    _check_pattern("consent_id", consent_id, CONSENT_ID_PATTERN)
    _check_pattern("person_id", person_id, PERSON_ID_PATTERN)
    _check_confirmed_intent(intent_id, confirm_intent_id)
    if not purposes or not purposes <= REGISTRABLE_CONSENT_PURPOSES or PURPOSE_RETAIN_REFERENCE not in purposes:
        raise PilotRefused("purposes_invalid", f"purposes must include {PURPOSE_RETAIN_REFERENCE!r} and only "
                                               f"{sorted(REGISTRABLE_CONSENT_PURPOSES)}")
    if subject_consented is not True:
        return _refusal("explicit_consent_missing")
    with closing(_open_archive(settings)) as conn:
        with read_snapshot(conn):
            row = intents.get(conn, intent_id)
            if row is None:
                return _refusal("intent_not_found")
            if not intents.fresh_check(conn, row, now_ms=to_ms(deps.clock()))["usable"]:
                return _refusal("intent_not_usable")
            if row["person_id"] != person_id:
                return _refusal("intent_person_mismatch")
    consent = ReuseConsent(consent_id, person_id, purposes, expires_at_ms, None)
    with _open_store(config, deps, replay=True) as (witness, store):
        registration = store.register_consent(consent, stop_lookup=witness, explicit_consent=subject_consented)
    return {"ok": registration.decision.allowed, "changed": registration.changed, "code": registration.decision.code}


def enroll(
    config: PilotConfig, settings: Settings, deps: PilotDependencies, *, intent_id: str, confirm_intent_id: str,
    consent_id: str, reference_id: str,
) -> dict[str, Any]:
    """Enrolls the named, confirmed intent under the named consent with the bounded local extractor."""
    _require_enabled(config, settings)
    _check_pattern("consent_id", consent_id, CONSENT_ID_PATTERN)
    _check_pattern("reference_id", reference_id, REFERENCE_ID_PATTERN)
    _check_confirmed_intent(intent_id, confirm_intent_id)
    model = _require_model(config)
    key = read_key_file(config)
    backend = deps.backend_factory(model)
    with closing(_open_archive(settings)) as conn:
        with _open_store(config, deps, replay=True) as (_, store):
            result = enroll_reference(conn, settings, intent_id, backend, store=store, reference_id=reference_id,
                                      consent_id=consent_id, key=key, key_id=config.key_id, clock=deps.clock)
    del key
    return {"ok": result.enrolled, "changed": result.changed, "code": result.code}


def revoke_consent(
    config: PilotConfig, deps: PilotDependencies, *, consent_id: str, confirm_consent_id: str, stop_id: str,
) -> dict[str, Any]:
    """Publishes a ``consent_revoked`` stop to the witness, then replays it into the store. Retry-safe.

    Not gated by ``enabled``. The witness publication is the authoritative step: if the store cannot be opened
    afterwards, the stop stays published and every later store access is refused until ``replay`` runs.
    """
    _check_pattern("consent_id", consent_id, CONSENT_ID_PATTERN)
    _check_pattern("stop_id", stop_id, STOP_ID_PATTERN)
    if confirm_consent_id != consent_id:
        raise PilotRefused("consent_not_confirmed", "--confirm-consent must repeat --consent-id exactly")
    with _open_witness(config, deps) as witness:
        record = None
        for _ in range(MAX_PUBLISH_ATTEMPTS):
            try:
                record = witness.publish_consent_revocation(stop_id=stop_id, consent_id=consent_id,
                                                            expected_head=witness.head())
                break
            except StaleWitnessHead:
                continue
            except StopConflict:
                return _refusal("stop_conflict")
        if record is None:
            raise PilotRefused("witness_busy", "the witness head kept moving; run 'revoke-consent' again")
    with _open_store(config, deps, replay=False) as (witness, store):
        applied = _replay_all(witness, store)
    return {"ok": True, "code": "consent_revoked", "witness_sequence": record.sequence, "applied": applied}


def purge_references(
    config: PilotConfig, settings: Settings, deps: PilotDependencies, *, apply: bool, include_ended: bool,
    confirm_erased_intent: str | None,
) -> dict[str, Any]:
    """Count or stop expired and optionally archive-ended references. Never read a key, audio or vector.

    Selected ids are permanent and never reused. The default preview does not replay outstanding stops.
    After an interrupted publication, replay first and recompute from the remaining live inventory.
    """
    if confirm_erased_intent is not None:
        _check_pattern("intent", confirm_erased_intent, intents.INTENT_ID_PATTERN)
        if not include_ended:
            raise PilotRefused("input_invalid", "--confirm-erased-intent requires --include-ended")
    with _open_store(config, deps, replay=False) as (witness, store):
        inventory = store.retention_inventory()
        ends = _expired_references(inventory)
        missing = None
        if include_ended:
            with closing(_open_archive(settings, readonly=True)) as archive, read_snapshot(archive):
                terminal, missing = _ended_sources(archive, inventory, confirm_erased_intent)
            # An explicit source stop is stronger evidence than a routine deadline.
            ends.update(terminal)
        if apply is True and ends:
            witness.publish_reference_ends(tuple(sorted(ends.items())), expected_head=inventory.checkpoint,
                                           not_before_ms=inventory.observed_at_ms)
            _replay_all(witness, store)
    return {"ok": True, "code": "purge_applied" if apply is True else "purge_preview",
            "selected": len(ends), "applied": len(ends) if apply is True else 0,
            "missing_intents": missing, "reasons": dict(Counter(ends.values()))}


def _expired_references(inventory: RetentionInventory) -> dict[str, EndedReason]:
    ends: dict[str, EndedReason] = {}
    for binding, consent_deadline in inventory.entries:
        if min(binding.audio_deadline_ms, consent_deadline) <= inventory.observed_at_ms:
            reason = "audio_expired" if binding.audio_deadline_ms <= consent_deadline else "consent_expired"
            ends[binding.reference_id] = reason
    return ends


def _ended_sources(
    archive: sqlite3.Connection, inventory: RetentionInventory, confirmed_erasure: str | None,
) -> tuple[dict[str, EndedReason], int]:
    """A missing row alone could also be an older archive. Count it separately unless erasure is known."""
    ends: dict[str, EndedReason] = {}
    confirmed = False
    missing = 0
    for binding, _ in inventory.entries:
        row = intents.get(archive, binding.source_intent_id)
        if row is None:
            if binding.source_intent_id == confirmed_erasure:
                confirmed = True
            elif not archive.execute("SELECT 1 FROM transcript_erasures WHERE recording_id = ?",
                                     (binding.source_recording_id,)).fetchone():
                missing += 1
                continue
            ends[binding.reference_id] = "erased"
        else:
            reason = _intent_end_reason(row, binding)
            if reason is not None:
                ends[binding.reference_id] = reason
    if confirmed_erasure is not None and not confirmed:
        raise PilotRefused("input_invalid", "the confirmed id must identify a missing source intent")
    return ends, missing


def _intent_end_reason(row: sqlite3.Row, binding: ReferenceBinding) -> EndedReason | None:
    if not {"person_id", "recording_id", "audio_expires_at_ms", "ended_reason"}.issubset(row.keys()):
        raise PilotRefused("source_invalid", "incomplete source intent metadata")
    if (row["person_id"] != binding.person_id or row["recording_id"] != binding.source_recording_id
            or row["audio_expires_at_ms"] != binding.audio_deadline_ms):
        raise PilotRefused("source_mismatch", "source intent differs from the retained reference")
    reason = row["ended_reason"]
    if reason is None:
        return None
    if reason not in intents.ENDED_REASONS:
        raise PilotRefused("source_invalid", "unrecognized source end reason")
    if reason == "audio_deleted":
        return "erased"
    if reason == "link_removed":
        return "unlinked"
    if reason == "segment_speaker_changed":
        return "reassigned"
    return "intent_ended"


def replay(config: PilotConfig, deps: PilotDependencies) -> dict[str, Any]:
    """Applies every published stop the store lacks. Not gated by ``enabled``."""
    with _open_store(config, deps, replay=False) as (witness, store):
        applied = _replay_all(witness, store)
        sequence = store.applied_checkpoint().sequence
    return {"ok": True, "code": "caught_up", "applied": applied, "applied_sequence": sequence}


def candidate(
    config: PilotConfig, settings: Settings, deps: PilotDependencies, *, query: QuerySpan,
) -> dict[str, Any]:
    """Read-only: proposes at most one confirmed person for one attested query span, for a human to check.

    Never replays, links, names or writes. A store behind the witness refuses (run ``replay`` first).
    """
    _require_enabled(config, settings)
    model = _require_model(config)
    key = read_key_file(config)
    backend = deps.backend_factory(model)
    with closing(_open_archive(settings)) as conn:
        derived = derive_query_embedding(conn, settings, query, backend, clock=deps.clock)
        if derived.code != SUCCEEDED or derived.embedding is None or derived.speaker_id is None:
            return _refusal(derived.code)
        embedding = derived.embedding
        slot = DiarizedSlotQuery(recording_id=query.recording_id, label=query.label, speaker_id=derived.speaker_id,
                                 extractor=embedding.extractor, span=embedding.span, vector=embedding.vector)
        del derived, embedding
        with _open_store(config, deps, replay=False) as (_, store):
            source = archive_checked_reference_source(store, conn, clock=deps.clock, key=key, key_id=config.key_id)
            proposal = propose_speaker_candidate(slot, source, enabled=True)
    del key
    return {
        "ok": proposal.code == "candidate",
        "code": proposal.code,
        "slot_speaker_id": proposal.slot_speaker_id,
        "candidate_person_id": proposal.candidate_person_id,
        "requires_human_confirmation": proposal.requires_human_confirmation,
        "calibrated": proposal.calibrated,
    }


def review_recording(
    config: PilotConfig, settings: Settings, deps: PilotDependencies, *,
    recording_id: str, limit: int, cursor: str | None,
) -> dict[str, Any]:
    """Compare short windows against consented examples without updating the archive or enrolling a probe."""
    _require_enabled(config, settings)
    try:
        request = ReviewRequest(recording_id, limit, cursor)
    except ValueError:
        raise PilotRefused("input_invalid", "invalid recording review request or cursor") from None
    model = _require_model(config)
    key = read_key_file(config)
    backend, detector = deps.review_factory(settings, model)
    with closing(_open_archive(settings, readonly=True)) as conn:
        with _open_store(config, deps, replay=False) as (_, store):
            source = archive_checked_reference_source(store, conn, clock=deps.clock, key=key, key_id=config.key_id)
            return review_page(conn, settings, request, backend=backend, detector=detector, source=source, clock=deps.clock)


def chunk_hint_candidate(
    config: PilotConfig, settings: Settings, deps: PilotDependencies, *, query: ChunkHintSpan,
) -> dict[str, Any]:
    """Read-only: proposes at most one confirmed person for ONE span under ONE exact chunk-local provider hint.

    The hint is addressed only by (recording, chunk index, ordinal); equal ordinals or provider labels of other
    chunks are never consulted (``agentch.voice_chunk_hint_span``). The proposal covers the one segment the span
    came from. Never replays, links, names, assigns a speaker or writes. Same gates as :func:`candidate`.
    """
    _require_enabled(config, settings)
    model = _require_model(config)
    key = read_key_file(config)
    backend = deps.backend_factory(model)
    with closing(_open_archive(settings)) as conn:
        derived = derive_chunk_hint_embedding(conn, settings, query, backend, clock=deps.clock)
        if derived.code != HINT_SUCCEEDED or derived.embedding is None or derived.segment_id is None:
            return _refusal(derived.code)
        embedding = derived.embedding
        hint = ChunkHintQuery(recording_id=query.recording_id, chunk_index=query.chunk_index, ordinal=query.ordinal,
                              segment_id=derived.segment_id, extractor=embedding.extractor, span=embedding.span,
                              vector=embedding.vector)
        del embedding
        with _open_store(config, deps, replay=False) as (_, store):
            source = archive_checked_reference_source(store, conn, clock=deps.clock, key=key, key_id=config.key_id)
            proposal = propose_chunk_hint_candidate(hint, source, enabled=True)
        if proposal.code == "candidate" and not chunk_hint_binding_is_current(conn, query, derived, clock=deps.clock):
            return _refusal("authorization_changed")
    del key
    return {
        "ok": proposal.code == "candidate",
        "code": proposal.code,
        "hint_key": proposal.hint_key,
        "segment_id": proposal.segment_id,
        "candidate_person_id": proposal.candidate_person_id,
        "requires_human_confirmation": proposal.requires_human_confirmation,
        "calibrated": proposal.calibrated,
    }


def _refusal(code: str) -> dict[str, Any]:
    return {"ok": False, "changed": False, "code": code}


def _check_pattern(name: str, value: object, pattern: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise PilotRefused("input_invalid", f"{name} must match {pattern}")


def _check_confirmed_intent(intent_id: str, confirm_intent_id: str) -> None:
    _check_pattern("intent", intent_id, intents.INTENT_ID_PATTERN)
    if confirm_intent_id != intent_id:
        raise PilotRefused("intent_not_confirmed", "--confirm-intent must repeat --intent exactly")
