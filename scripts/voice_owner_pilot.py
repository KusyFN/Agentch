"""One-shot, local-only owner voice pilot on a Mac: one pairwise similarity, nothing kept (Issue #66).

The owner records three separate solo WAVs of their own voice into a dedicated owner-only folder that is not synced,
writes a short-lived consent file for exactly those three files into the same folder, and runs this command once.
The first two files are references, the third is a blind holdout query. The command reports three cosine
similarities between ERes2Net features (reference vs reference, query vs each reference) on stdout and exits.

``bind --reference FILE --reference FILE --query FILE``
  Prints the identity (device, inode, size, mtime_ns, ctime_ns) of each file for the consent file. It only calls ``lstat``:
  no audio file is opened or read.

``run --consent FILE --reference FILE --reference FILE --query FILE --model FILE --model-sha256 HEX``
  The steps run in this order, and the first failure ends the run with a fixed code:

  1. **Consent before any audio read.** The consent file must be in the same folder as the three WAVs, owned by the
     current user, not writable by group or others, and hold exactly the fields of :data:`CONSENT_FORMAT`: the fixed
     purpose, subject and retention, a validity window of at most :data:`MAX_CONSENT_SECONDS` that contains the
     current time, the pinned model digest, and the identity of each of the three files. It is held open with an
     exclusive ``flock`` so that a second concurrent run with the same consent is refused.
  2. **Folder and bindings (metadata only).** The folder must be owned by the current user with no group or other
     permission bits, and must not lie in a known synced location (iCloud Drive, Desktop, Documents, File Provider
     cloud storage, Dropbox, Google Drive, OneDrive, Box). Each path's ``lstat`` must equal its consent binding.
  3. **Model.** The model must be the pinned ERes2Net file (:data:`PINNED_MODEL_SHA256`); it is hashed, loaded on CPU
     from that explicit path and checked again by :func:`agentch.voice_embedding.build_sherpa_embedding_backend`.
  4. **Exact snapshot.** The consent is checked again, then ``voice_pilot_file_check.snapshot_roles`` reads each file
     once with all of its checks (canonical 16 kHz mono PCM16, 3 to 120 s, no metadata chunk, no change during the
     read, no shared file or content). Afterwards each path must still match its binding.
  5. **Features in memory.** Before each embedding the consent is checked again. The leading
     ``min(duration, 15 s)`` of each snapshot is embedded with :func:`agentch.voice_embedding.embed_wav_span`; the
     snapshot bytes are never written and no path is opened again.
  6. **Output.** The consent is checked a last time, then one JSON object is printed: three similarities rounded to
     two decimals, fixed caveats (not calibrated, no decision, no false-accept rate), per-role durations and stage
     durations.

"Revoked" means the consent file was removed, replaced or edited after it was read (the owner revokes by deleting or
editing their own file). "Single run" is enforced by the short window, the file bindings and the lock against a
concurrent run; a second run inside the window is not prevented, because remembering a used consent would need a
file. The owner deletes the consent file after the run.

Nothing is written: no audio, feature vector, score, transcript, name, path, hash or log, and no file is created,
copied, renamed or deleted (the inputs and the consent file stay in place; the owner deletes them). References to
the audio and the vectors are dropped before exit, but memory is not securely erased. Output and error messages
never contain a path, a file name, a hash or a feature value. No socket is opened by this module.

The similarities are descriptive only. No threshold is calibrated, no identification or enrollment happens, and a
high value proves neither identity nor a low false-accept rate.

Exit 0: similarities printed; 2: refused (one JSON object with ``ok: false``, ``code``, ``stage`` and ``role``).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import stat
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from agentch.config import ConfigError
from agentch.voice_embedding import (
    EmbeddingBackend,
    VoiceEmbeddingError,
    build_sherpa_embedding_backend,
    embed_wav_span,
)
from agentch.voice_match_preview import SpanQuality
from agentch.wav_span import MAX_SPAN_MS, WavSpan
from scripts import voice_pilot_file_check as file_check

PILOT_FORMAT = "agentch.voice-owner-pilot.v1"
CONSENT_FORMAT = "agentch.voice-owner-pilot-consent.v1"
CONSENT_PURPOSE = "owner_solo_pairwise_similarity_once"
CONSENT_SUBJECT = "owner_self"
CONSENT_RETENTION = "none"
CONSENT_FIELDS = frozenset({"format", "purpose", "subject", "retention", "attests_solo_separate_capture",
                            "issued_at", "expires_at", "model_sha256", "files"})
BINDING_FIELDS = ("device", "inode", "size", "mtime_ns", "ctime_ns")
MAX_CONSENT_SECONDS = 15 * 60  # long enough to load the model and run once, short enough to be single-use in practice
MAX_CONSENT_BYTES = 4096
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# 3D-Speaker ERes2Net base, the embedding model already reviewed in docs/diarization-model-smoke.md.
PINNED_MODEL_SHA256 = "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498"
SIMILARITY_DECIMALS = 2  # coarse on purpose: a descriptive value, not a score to tune a threshold on
# Folders below the home directory that macOS or a sync client commonly uploads. A heuristic, not a proof: the owner
# still chooses a local folder (see docs/voice-owner-pilot.md).
SYNCED_HOME_SUBPATHS = ("Desktop", "Documents", "Library/Mobile Documents", "Library/CloudStorage", "Dropbox",
                        "Google Drive", "OneDrive", "Box")
SYNCED_NAME_MARKERS = ("icloud", "dropbox", "onedrive", "google drive", "googledrive", "cloudstorage")
HEADER_BYTES = file_check.CANONICAL_HEADER_BYTES
ROLES = file_check.ROLES
PAIRS = (("reference_pair", "reference_1", "reference_2"),
         ("query_vs_reference_1", "query", "reference_1"),
         ("query_vs_reference_2", "query", "reference_2"))

BackendFactory = Callable[[Path, str], EmbeddingBackend]
Clock = Callable[[], datetime]


class PilotRefused(Exception):
    """A step refused. ``code`` and ``stage`` are fixed, ``role`` is one of ROLES or None; none holds a path."""

    def __init__(self, code: str, stage: str, message: str, role: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.role = role


@dataclass(frozen=True)
class FileBinding:
    """The identity of one file at the time of consent. Equal ``lstat`` values mean the same unmodified file."""

    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def of(cls, info: os.stat_result) -> FileBinding:
        return cls(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@dataclass(frozen=True)
class ConsentGate:
    """A consent that passed its checks. ``identity`` is the consent file's own lstat at the time it was read."""

    path: str
    identity: tuple[int, int, int, int, int]
    expires_at: datetime
    bindings: Mapping[str, FileBinding]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _file_identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


# --- consent ---------------------------------------------------------------------------------------------------------


def _refuse_consent(code: str, message: str) -> PilotRefused:
    return PilotRefused(code, "consent", message)


def _strict_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _refuse_consent("consent_invalid", "the consent file repeats a field")
    return dict(pairs)


def _parse_time(value: object, field_name: str) -> datetime:
    if not isinstance(value, str):
        raise _refuse_consent("consent_invalid", f"{field_name} must be a UTC time like 2026-12-13T10:00:00Z")
    try:
        return datetime.strptime(value, TIME_FORMAT).replace(tzinfo=timezone.utc)
    except ValueError:
        raise _refuse_consent("consent_invalid", f"{field_name} must be a UTC time like 2026-12-13T10:00:00Z") from None


def _parse_bindings(raw: object) -> dict[str, FileBinding]:
    if not isinstance(raw, dict) or set(raw) != set(ROLES):
        raise _refuse_consent("consent_invalid", f"files must bind exactly {list(ROLES)}")
    bindings = {}
    for role in ROLES:
        entry = raw[role]
        if not isinstance(entry, dict) or set(entry) != set(BINDING_FIELDS) or any(
                isinstance(entry[name], bool) or not isinstance(entry[name], int) or entry[name] < 0
                for name in BINDING_FIELDS):
            raise _refuse_consent("consent_invalid", f"files.{role} must hold the integers {list(BINDING_FIELDS)}")
        bindings[role] = FileBinding(**{name: entry[name] for name in BINDING_FIELDS})
    return bindings


def _parse_consent(raw: bytes, path: str, identity: tuple[int, int, int, int, int], model_sha256: str,
                   now: datetime) -> ConsentGate:
    """Validates the consent document; every field is required and compared exactly."""
    try:
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_strict_json_object)
    except (UnicodeDecodeError, ValueError):
        raise _refuse_consent("consent_invalid", "the consent file is not a JSON object") from None
    if not isinstance(document, dict) or set(document) != CONSENT_FIELDS:
        raise _refuse_consent("consent_invalid", f"the consent must hold exactly the fields {sorted(CONSENT_FIELDS)}")
    expected = {"format": CONSENT_FORMAT, "purpose": CONSENT_PURPOSE, "subject": CONSENT_SUBJECT,
                "retention": CONSENT_RETENTION}
    for name, value in expected.items():
        if document[name] != value:
            raise _refuse_consent("consent_out_of_scope", f"{name} must be {value!r}")
    if document["attests_solo_separate_capture"] is not True:
        raise _refuse_consent("consent_out_of_scope", "attests_solo_separate_capture must be true")
    if document["model_sha256"] != model_sha256:
        raise _refuse_consent("consent_out_of_scope", "the consent names another model")
    issued_at = _parse_time(document["issued_at"], "issued_at")
    expires_at = _parse_time(document["expires_at"], "expires_at")
    if not issued_at < expires_at <= issued_at + timedelta(seconds=MAX_CONSENT_SECONDS):
        raise _refuse_consent("consent_window_invalid",
                              f"expires_at must be after issued_at and at most {MAX_CONSENT_SECONDS} s later")
    if now < issued_at:
        raise _refuse_consent("consent_not_yet_valid", "issued_at is in the future")
    if now >= expires_at:
        raise _refuse_consent("consent_expired", "the consent has expired")
    return ConsentGate(path=path, identity=identity, expires_at=expires_at, bindings=_parse_bindings(document["files"]))


def open_consent(raw_path: str, model_sha256: str, now: datetime) -> tuple[int, ConsentGate]:
    """Opens, locks and validates the consent file. Returns the locked descriptor (the caller closes it)."""
    path = _plain_path(raw_path, None, "consent")
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        raise _refuse_consent("consent_missing", "the consent file does not exist") from None
    if not stat.S_ISREG(info.st_mode):
        raise _refuse_consent("consent_not_regular", "the consent file is not a regular file")
    if info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise _refuse_consent("consent_not_private", "the consent file must be yours and not writable by others")
    if not 0 < info.st_size <= MAX_CONSENT_BYTES:
        raise _refuse_consent("consent_invalid", f"the consent file must be 1 to {MAX_CONSENT_BYTES} bytes")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        raise _refuse_consent("consent_unreadable", "the consent file could not be opened read-only") from None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise _refuse_consent("consent_in_use", "another run holds this consent") from None
        opened = os.fstat(fd)
        if _file_identity(opened) != _file_identity(info):
            raise _refuse_consent("consent_revoked", "the consent file changed while it was opened")
        raw = os.read(fd, MAX_CONSENT_BYTES + 1)
        if len(raw) != opened.st_size or _file_identity(os.fstat(fd)) != _file_identity(opened):
            raise _refuse_consent("consent_revoked", "the consent file changed while it was read")
        gate = _parse_consent(raw, path, _file_identity(opened), model_sha256, now)
    except BaseException:
        os.close(fd)
        raise
    return fd, gate


def recheck_consent(gate: ConsentGate, now: datetime, stage: str) -> None:
    """Refuses if the consent file was removed, replaced or edited since it was read, or if it has expired."""
    try:
        current = _file_identity(os.lstat(gate.path))
    except FileNotFoundError:
        current = None
    if current != gate.identity:
        raise PilotRefused("consent_revoked", stage, "the consent file was removed or changed")
    if now >= gate.expires_at:
        raise PilotRefused("consent_expired", stage, "the consent expired during the run")


# --- folder and file bindings (metadata only) ------------------------------------------------------------------------


def _plain_path(raw: str, role: str | None, stage: str) -> str:
    try:
        return file_check._require_plain_path(raw, role or "consent")
    except file_check.FileCheckRefused as exc:
        raise PilotRefused(exc.code, stage, str(exc), role) from None


def _is_synced_location(folder: str, home: str) -> bool:
    lowered = folder.lower()
    if any(marker in lowered for marker in SYNCED_NAME_MARKERS):
        return True
    return any(os.path.commonpath([folder, os.path.join(home, sub)]) == os.path.join(home, sub)
               for sub in SYNCED_HOME_SUBPATHS)


def check_folder(gate: ConsentGate, paths: Mapping[str, str], home: str) -> None:
    """The consent and the three WAVs share one owner-only folder outside the known synced locations."""
    folder = os.path.dirname(gate.path)
    for role, path in paths.items():
        if os.path.dirname(path) != folder:
            raise PilotRefused("folder_mismatch", "binding", f"{role}: put the file in the consent file's folder",
                               role)
    info = os.lstat(folder)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PilotRefused("folder_not_private", "binding", "the folder must be yours with mode 0700")
    if _is_synced_location(folder, os.path.realpath(home)):
        raise PilotRefused("folder_synced", "binding", "the folder is in a synced location; use a local folder")


def current_bindings(paths: Mapping[str, str], stage: str) -> dict[str, FileBinding]:
    """``lstat`` of each path; refuses a missing file, a link or a non-regular file. Never opens a file."""
    bindings = {}
    for role, raw in paths.items():
        path = _plain_path(raw, role, stage)
        try:
            bindings[role] = FileBinding.of(file_check._lstat_regular(path, role))
        except file_check.FileCheckRefused as exc:
            raise PilotRefused(exc.code, stage, str(exc), role) from None
    return bindings


def require_bindings(gate: ConsentGate, paths: Mapping[str, str], stage: str) -> None:
    for role, binding in current_bindings(paths, stage).items():
        if binding != gate.bindings[role]:
            raise PilotRefused("binding_mismatch", stage, f"{role}: the file is not the one named in the consent",
                               role)


# --- features in memory ----------------------------------------------------------------------------------------------


def leading_span(content: bytes, frames: int) -> tuple[WavSpan, int]:
    """The leading ``min(duration, 15 s)`` of a checked canonical WAV, as a read-only view of the snapshot bytes."""
    end_ms = min(frames * 1000 // file_check.SAMPLE_RATE, MAX_SPAN_MS)
    end_sample = end_ms * file_check.SAMPLE_RATE // 1000
    samples = np.frombuffer(content, dtype="<i2", count=end_sample, offset=HEADER_BYTES).astype(np.int16, copy=False)
    samples.flags.writeable = False
    return WavSpan(start_sample=0, end_sample=end_sample, source_samples=frames, samples=samples), end_ms


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def pairwise_similarity(units: Mapping[str, np.ndarray]) -> dict[str, float]:
    return {name: round(float(np.dot(units[a], units[b])), SIMILARITY_DECIMALS) for name, a, b in PAIRS}


# --- one run ---------------------------------------------------------------------------------------------------------


def _default_backend_factory(model: Path, sha256: str) -> EmbeddingBackend:
    return build_sherpa_embedding_backend(model, sha256)


class _Timer:
    def __init__(self) -> None:
        self.durations_ms: dict[str, int] = {}
        self._start = time.monotonic()

    def lap(self, stage: str) -> None:
        now = time.monotonic()
        self.durations_ms[stage] = int((now - self._start) * 1000)
        self._start = now


def run_pilot(*, consent: str, references: Sequence[str], queries: Sequence[str], model: str, model_sha256: str,
              backend_factory: BackendFactory = _default_backend_factory, clock: Clock = _utc_now,
              home: str | None = None) -> dict[str, object]:
    """Runs the steps of the module docstring and returns the output object. Raises PilotRefused."""
    if len(references) != 2 or len(queries) != 1:
        raise PilotRefused("role_count_invalid", "arguments", "give exactly two --reference files and one --query file")
    if model_sha256 != PINNED_MODEL_SHA256:
        raise PilotRefused("model_not_pinned", "arguments", "only the pinned ERes2Net model is accepted")
    paths = dict(zip(ROLES, (*references, *queries)))
    timer = _Timer()

    fd, gate = open_consent(consent, model_sha256, clock())
    try:
        check_folder(gate, paths, home if home is not None else str(Path.home()))
        require_bindings(gate, paths, "binding")
        timer.lap("consent_and_bindings")

        try:
            backend = backend_factory(Path(model), model_sha256)
        except ConfigError as exc:  # VoiceEmbeddingConfigError messages are path-free by contract
            raise PilotRefused("model_refused", "model", f"local model refused ({type(exc).__name__})") from None
        timer.lap("model_load")

        recheck_consent(gate, clock(), "file_check")
        try:
            snapshot = file_check.snapshot_roles(references, queries)
        except file_check.FileCheckRefused as exc:
            raise PilotRefused(exc.code, "file_check", str(exc), exc.role) from None
        for checked in snapshot.files:
            actual = FileBinding(checked.device, checked.inode, checked.size, checked.mtime_ns, checked.ctime_ns)
            if actual != gate.bindings[checked.role]:
                raise PilotRefused("binding_mismatch", "file_check", "snapshot was not the consented file",
                                   checked.role)
        require_bindings(gate, paths, "file_check")
        timer.lap("file_check")

        units: dict[str, np.ndarray] = {}
        files: dict[str, dict[str, int]] = {}
        for checked in snapshot.files:
            recheck_consent(gate, clock(), "embedding")
            pcm, end_ms = leading_span(snapshot.content[checked.role], checked.frames)
            # The owner attests a solo recording without overlap or noise; nothing here verifies it.
            quality = SpanQuality(speech_ms=end_ms, overlap=False, noisy=False)
            try:
                feature = embed_wav_span(pcm, 0, end_ms, quality, backend)
            except VoiceEmbeddingError as exc:
                raise PilotRefused("embedding_refused", "embedding", str(exc), checked.role) from None
            units[checked.role] = _unit(feature.vector)
            files[checked.role] = {"duration_ms": checked.duration_ms, "embedded_ms": end_ms}
            del pcm, feature
        del snapshot  # the audio bytes: dropped, not securely erased
        similarity = pairwise_similarity(units)
        units.clear()
        timer.lap("embedding")

        recheck_consent(gate, clock(), "output")
    finally:
        os.close(fd)
    return {
        "ok": True,
        "code": "similarity_reported",
        "format": PILOT_FORMAT,
        "similarity": similarity,
        "measure": "cosine_similarity_eres2net_leading_span",
        "calibration": "not_calibrated",
        "decision": "none",
        "false_accept_rate": "not_measured",
        "speaker_identity": "not_verified",
        "files": files,
        "durations_ms": timer.durations_ms,
        "retained": "nothing_written",
    }


# --- command line ----------------------------------------------------------------------------------------------------


class PrivateArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # argparse's default diagnostic can repeat an argument verbatim, and an argument can be a path.
        raise PilotRefused("arguments_invalid", "arguments", "invalid arguments; run with --help")


def _add_roles(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--reference", action="append", default=[], metavar="FILE",
                        help="absolute path of a reference WAV; give exactly two")
    parser.add_argument("--query", action="append", default=[], metavar="FILE",
                        help="absolute path of the blind holdout WAV; give exactly one")


def _build_parser() -> argparse.ArgumentParser:
    parser = PrivateArgumentParser(prog="voice-owner-pilot",
                                   description="One-shot local owner voice pilot; prints similarities, writes nothing.")
    commands = parser.add_subparsers(dest="command", required=True)
    bind = commands.add_parser("bind", help="print the file identities for the consent file (lstat only)")
    _add_roles(bind)
    run = commands.add_parser("run", help="check consent, compare the three files in memory, print, exit")
    _add_roles(run)
    run.add_argument("--consent", required=True, metavar="FILE", help="absolute path of the consent JSON file")
    run.add_argument("--model", required=True, metavar="FILE", help="absolute path of the local ERes2Net .onnx file")
    run.add_argument("--model-sha256", required=True, metavar="HEX", help="SHA-256 of the model; must be the pinned one")
    return parser


def bind_files(references: Sequence[str], queries: Sequence[str]) -> dict[str, object]:
    if len(references) != 2 or len(queries) != 1:
        raise PilotRefused("role_count_invalid", "arguments", "give exactly two --reference files and one --query file")
    bindings = current_bindings(dict(zip(ROLES, (*references, *queries))), "binding")
    return {"ok": True, "code": "bindings", "files": {role: vars(binding) for role, binding in bindings.items()}}


def main(argv: list[str] | None = None, *, emit: Callable[[str], None] = print,
         backend_factory: BackendFactory = _default_backend_factory, clock: Clock = _utc_now,
         home: str | None = None) -> int:
    try:
        args = _build_parser().parse_args(argv)
        if args.command == "bind":
            result = bind_files(args.reference, args.query)
        else:
            result = run_pilot(consent=args.consent, references=args.reference, queries=args.query, model=args.model,
                               model_sha256=args.model_sha256, backend_factory=backend_factory, clock=clock,
                               home=home)
    except PilotRefused as exc:
        print(f"voice-owner-pilot: {exc}", file=sys.stderr)
        emit(json.dumps({"ok": False, "code": exc.code, "stage": exc.stage, "role": exc.role}, sort_keys=True))
        return 2
    except OSError as exc:
        # An OSError message and its traceback name the path; report the type only.
        print(f"voice-owner-pilot: a file system call failed ({type(exc).__name__})", file=sys.stderr)
        emit(json.dumps({"ok": False, "code": "io_error", "stage": None, "role": None}, sort_keys=True))
        return 2
    emit(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
