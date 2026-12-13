"""SYNTHETIC-only tests for the one-shot owner voice pilot (scripts/voice_owner_pilot.py, Issue #66).

Every WAV is fabricated here from a deterministic pseudo-random byte pattern, the model file is never created and the
embedding backend is a stand-in injected through ``backend_factory``. Every IPv4/IPv6 socket and name lookup is
refused. The tests check the consent gate (before any audio read and again before the embeddings and the output),
the folder and file bindings, the reuse of the file check, the output contents and that nothing is written.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import socket
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agentch.voice_embedding import VoiceEmbeddingConfigError
from agentch.voice_match_preview import ExtractorSpec
from scripts import voice_owner_pilot as pilot
from scripts import voice_pilot_file_check as file_check
from test_voice_pilot_file_check import pcm, wav

NOW = datetime(2026, 12, 13, 10, 0, tzinfo=timezone.utc)
DIM = 16
SPEC = ExtractorSpec(namespace="test.owner-pilot", fingerprint=pilot.PINNED_MODEL_SHA256, dimension=DIM)
VOICE_DIRECTION = np.linspace(1.0, 2.0, DIM)


class Clock:
    """A settable clock: tests move ``now`` from inside a stage to simulate expiry during the run."""

    def __init__(self, now: datetime = NOW) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class StandInBackend:
    """Stand-in EmbeddingBackend: one shared direction plus a small jitter from the waveform. ``during`` runs inside
    the ``n``-th embed call (1-based)."""

    spec = SPEC

    def __init__(self, during: Callable[[], None] | None = None, on_call: int = 1) -> None:
        self.calls = 0
        self.during = during
        self.on_call = on_call

    def embed(self, waveform: np.ndarray) -> object:
        self.calls += 1
        if self.during is not None and self.calls == self.on_call:
            self.during()
        digest = hashlib.sha256(waveform.tobytes()).digest()
        return VOICE_DIRECTION + (np.frombuffer(digest[:DIM], dtype=np.uint8) / 255.0 - 0.5) * 0.2


class Factory:
    """Stand-in for build_sherpa_embedding_backend; never opens the model path."""

    def __init__(self, backend: StandInBackend | None = None, during: Callable[[], None] | None = None,
                 error: Exception | None = None) -> None:
        self.backend = backend or StandInBackend()
        self.during = during
        self.error = error
        self.calls: list[tuple[Path, str]] = []

    def __call__(self, model: Path, sha256: str) -> StandInBackend:
        self.calls.append((model, sha256))
        if self.during is not None:
            self.during()
        if self.error is not None:
            raise self.error
        return self.backend


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def guard(original: Any) -> Any:
        def guarded(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
            if self.family in (socket.AF_INET, socket.AF_INET6):
                raise AssertionError("the owner pilot must not open a network socket")
            return original(self, *args, **kwargs)
        return guarded

    def no_lookup(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the owner pilot must not resolve a name")

    for name in ("connect", "connect_ex", "bind", "listen"):
        monkeypatch.setattr(socket.socket, name, guard(getattr(socket.socket, name)))
    for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "create_connection"):
        monkeypatch.setattr(socket, name, no_lookup)


@pytest.fixture
def base(tmp_path: Path) -> Path:
    return Path(os.path.realpath(tmp_path))  # macOS: /private/var/..., never a symbolic link


@pytest.fixture
def folder(base: Path) -> Path:
    path = base / "owner-pilot"
    os.mkdir(path)
    os.chmod(path, 0o700)
    return path


@pytest.fixture
def home(base: Path) -> str:
    return str(base / "home")  # the folder is not below it, so the synced-location check passes


def write(path: Path, content: bytes) -> str:
    path.write_bytes(content)
    return str(path)


def generated_files(folder: Path) -> dict[str, str]:
    return {"reference_1": write(folder / "ref-a.wav", wav(pcm(1, 4000))),
            "reference_2": write(folder / "ref-b.wav", wav(pcm(2, 5000))),
            "query": write(folder / "query.wav", wav(pcm(3, 3500)))}


def bindings_of(paths: dict[str, str]) -> dict[str, dict[str, int]]:
    result = {}
    for role, path in paths.items():
        info = os.lstat(path)
        result[role] = {"device": info.st_dev, "inode": info.st_ino, "size": info.st_size,
                        "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns}
    return result


def consent_document(paths: dict[str, str], **overrides: Any) -> dict[str, Any]:
    document = {
        "format": pilot.CONSENT_FORMAT, "purpose": pilot.CONSENT_PURPOSE, "subject": pilot.CONSENT_SUBJECT,
        "retention": pilot.CONSENT_RETENTION, "attests_solo_separate_capture": True,
        "issued_at": (NOW - timedelta(minutes=1)).strftime(pilot.TIME_FORMAT),
        "expires_at": (NOW + timedelta(minutes=9)).strftime(pilot.TIME_FORMAT),
        "model_sha256": pilot.PINNED_MODEL_SHA256, "files": bindings_of(paths),
    }
    document.update(overrides)
    return document


def write_consent(folder: Path, document: dict[str, Any] | str, mode: int = 0o600) -> str:
    path = folder / "consent.json"
    path.write_text(document if isinstance(document, str) else json.dumps(document))
    os.chmod(path, mode)
    return str(path)


def run(paths: dict[str, str], consent: str, home: str, *, factory: Factory | None = None, clock: Clock | None = None,
        sha256: str = pilot.PINNED_MODEL_SHA256, model: str | None = None) -> tuple[int, dict[str, Any], str]:
    printed: list[str] = []
    argv = ["run", "--consent", consent, "--reference", paths["reference_1"], "--reference", paths["reference_2"],
            "--query", paths["query"], "--model", model or str(Path(consent).parent.parent / "no-model.onnx"),
            "--model-sha256", sha256]
    code = pilot.main(argv, emit=printed.append, backend_factory=factory or Factory(), clock=clock or Clock(),
                      home=home)
    assert len(printed) == 1
    return code, json.loads(printed[0]), printed[0]


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records each audio read of the file check (one entry per opened WAV)."""
    opened: list[str] = []
    original = file_check._read_stable

    def recording(path: str, role: str) -> Any:
        opened.append(role)
        return original(path, role)

    monkeypatch.setattr(file_check, "_read_stable", recording)
    return opened


def refused(result: dict[str, Any], code: str, stage: str, role: str | None = None) -> None:
    assert result == {"ok": False, "code": code, "stage": stage, "role": role}


# --- passing run -----------------------------------------------------------------------------------------------------


def test_run_prints_three_uncalibrated_similarities_and_writes_nothing(folder: Path, home: str, reads: list[str],
                                                                       capsys: pytest.CaptureFixture) -> None:
    paths = generated_files(folder)
    consent = write_consent(folder, consent_document(paths))
    before = {p: (Path(p).read_bytes(), os.stat(p).st_mtime_ns) for p in (*paths.values(), consent)}
    listing = sorted(os.listdir(folder.parent))
    factory = Factory()

    code, result, raw = run(paths, consent, home, factory=factory)

    assert code == 0
    assert set(result) == {"ok", "code", "format", "similarity", "measure", "calibration", "decision",
                           "false_accept_rate", "speaker_identity", "files", "durations_ms", "retained"}
    assert (result["ok"], result["code"], result["format"]) == (True, "similarity_reported", pilot.PILOT_FORMAT)
    assert (result["calibration"], result["decision"], result["false_accept_rate"], result["speaker_identity"],
            result["retained"]) == ("not_calibrated", "none", "not_measured", "not_verified", "nothing_written")
    assert set(result["similarity"]) == {"reference_pair", "query_vs_reference_1", "query_vs_reference_2"}
    assert all(0.9 <= value <= 1.0 and round(value, 2) == value for value in result["similarity"].values())
    assert result["files"] == {"reference_1": {"duration_ms": 4000, "embedded_ms": 4000},
                               "reference_2": {"duration_ms": 5000, "embedded_ms": 5000},
                               "query": {"duration_ms": 3500, "embedded_ms": 3500}}
    assert set(result["durations_ms"]) == {"consent_and_bindings", "model_load", "file_check", "embedding"}
    assert reads == list(pilot.ROLES)  # each file is read exactly once
    assert factory.calls == [(folder.parent / "no-model.onnx", pilot.PINNED_MODEL_SHA256)]
    assert factory.backend.calls == 3
    # No path, file name or hash leaks, and nothing changed or appeared on disk.
    leaked = [str(folder), "ref-a", "ref-b", "query.wav", "consent.json", "no-model"]
    leaked += [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths.values()]
    stderr = capsys.readouterr().err
    assert not any(item in raw or item in stderr for item in leaked)
    assert {p: (Path(p).read_bytes(), os.stat(p).st_mtime_ns) for p in (*paths.values(), consent)} == before
    assert sorted(os.listdir(folder.parent)) == listing
    assert sorted(os.listdir(folder)) == ["consent.json", "query.wav", "ref-a.wav", "ref-b.wav"]


def test_long_file_embeds_only_the_leading_fifteen_seconds(folder: Path, home: str) -> None:
    paths = generated_files(folder)
    paths["reference_2"] = write(folder / "ref-b.wav", wav(pcm(2, 20_000)))
    code, result, _ = run(paths, write_consent(folder, consent_document(paths)), home)
    assert code == 0
    assert result["files"]["reference_2"] == {"duration_ms": 20_000, "embedded_ms": 15_000}


def test_bind_prints_lstat_identities_without_opening_a_file(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = generated_files(folder)

    def no_open(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("bind must not open a file")

    monkeypatch.setattr(os, "open", no_open)
    printed: list[str] = []
    code = pilot.main(["bind", "--reference", paths["reference_1"], "--reference", paths["reference_2"],
                       "--query", paths["query"]], emit=printed.append)
    assert code == 0
    assert json.loads(printed[0]) == {"ok": True, "code": "bindings", "files": bindings_of(paths)}
    assert str(folder) not in printed[0]


# --- consent: refused before any audio read --------------------------------------------------------------------------


def test_missing_consent_refuses_before_reading_audio_or_loading_the_model(folder: Path, home: str,
                                                                           reads: list[str]) -> None:
    paths = generated_files(folder)
    factory = Factory()
    code, result, _ = run(paths, str(folder / "consent.json"), home, factory=factory)
    assert code == 2
    refused(result, "consent_missing", "consent")
    assert reads == [] and factory.calls == []


def _at(delta: timedelta) -> str:
    return (NOW + delta).strftime(pilot.TIME_FORMAT)


@pytest.mark.parametrize(("overrides", "code"), [
    ({"expires_at": _at(timedelta(seconds=-1))}, "consent_expired"),
    ({"expires_at": _at(timedelta(0))}, "consent_expired"),
    ({"issued_at": _at(timedelta(minutes=1))}, "consent_not_yet_valid"),
    ({"issued_at": _at(timedelta(minutes=-10)), "expires_at": _at(timedelta(minutes=6))}, "consent_window_invalid"),
    ({"purpose": "enroll"}, "consent_out_of_scope"),
    ({"subject": "someone_else"}, "consent_out_of_scope"),
    ({"retention": "30_days"}, "consent_out_of_scope"),
    ({"attests_solo_separate_capture": False}, "consent_out_of_scope"),
    ({"model_sha256": "0" * 64}, "consent_out_of_scope"),
    ({"issued_at": "2026-12-13T09:59:00+00:00"}, "consent_invalid"),
    ({"extra": "field"}, "consent_invalid"),
    ({"files": {"reference_1": {}, "reference_2": {}}}, "consent_invalid"),
])
def test_invalid_expired_or_out_of_scope_consent_is_refused_before_reading(
        folder: Path, home: str, reads: list[str], overrides: dict[str, Any], code: str) -> None:
    paths = generated_files(folder)
    factory = Factory()
    exit_code, result, _ = run(paths, write_consent(folder, consent_document(paths, **overrides)), home,
                               factory=factory)
    assert exit_code == 2
    refused(result, code, "consent")
    assert reads == [] and factory.calls == []


def test_consent_with_a_repeated_field_or_not_a_json_object_is_refused(folder: Path, home: str,
                                                                       reads: list[str]) -> None:
    paths = generated_files(folder)
    text = json.dumps(consent_document(paths))
    repeated = text[:-1] + ', "retention": "none"}'
    for document in (repeated, "not json", "[]"):
        code, result, _ = run(paths, write_consent(folder, document), home)
        assert code == 2
        refused(result, "consent_invalid", "consent")
    assert reads == []


def test_consent_writable_by_others_is_refused(folder: Path, home: str, reads: list[str]) -> None:
    paths = generated_files(folder)
    code, result, _ = run(paths, write_consent(folder, consent_document(paths), mode=0o622), home)
    assert code == 2
    refused(result, "consent_not_private", "consent")
    assert reads == []


def test_a_concurrent_run_holding_the_consent_is_refused(folder: Path, home: str, reads: list[str]) -> None:
    paths = generated_files(folder)
    consent = write_consent(folder, consent_document(paths))
    holder = os.open(consent, os.O_RDONLY)
    try:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code, result, _ = run(paths, consent, home)
    finally:
        os.close(holder)
    assert code == 2
    refused(result, "consent_in_use", "consent")
    assert reads == []


def test_unpinned_model_is_refused_before_the_consent_is_opened(folder: Path, home: str, reads: list[str]) -> None:
    paths = generated_files(folder)
    factory = Factory()
    code, result, _ = run(paths, str(folder / "absent.json"), home, factory=factory, sha256="1" * 64)
    assert code == 2
    refused(result, "model_not_pinned", "arguments")
    assert reads == [] and factory.calls == []


# --- folder and bindings ---------------------------------------------------------------------------------------------


def test_file_outside_the_consent_folder_is_refused(folder: Path, base: Path, home: str, reads: list[str]) -> None:
    paths = generated_files(folder)
    paths["query"] = write(base / "outside.wav", wav(pcm(3, 3500)))
    code, result, _ = run(paths, write_consent(folder, consent_document(paths)), home)
    assert code == 2
    refused(result, "folder_mismatch", "binding", "query")
    assert reads == []


def test_folder_accessible_by_others_is_refused(folder: Path, home: str, reads: list[str]) -> None:
    paths = generated_files(folder)
    consent = write_consent(folder, consent_document(paths))
    os.chmod(folder, 0o755)
    code, result, _ = run(paths, consent, home)
    assert code == 2
    refused(result, "folder_not_private", "binding")
    assert reads == []


@pytest.mark.parametrize("synced_parent", ["Documents", "Library/Mobile Documents/com~apple~CloudDocs"])
def test_folder_in_a_synced_location_is_refused(base: Path, reads: list[str], synced_parent: str) -> None:
    home = base / "home"
    folder = home / synced_parent / "pilot"
    os.makedirs(folder)
    os.chmod(folder, 0o700)
    paths = generated_files(folder)
    code, result, _ = run(paths, write_consent(folder, consent_document(paths)), str(home))
    assert code == 2
    refused(result, "folder_synced", "binding")
    assert reads == []


def test_file_changed_after_consent_is_refused_before_reading(folder: Path, home: str, reads: list[str]) -> None:
    paths = generated_files(folder)
    consent = write_consent(folder, consent_document(paths))
    write(Path(paths["reference_2"]), wav(pcm(9, 5000)))  # same size
    os.utime(paths["reference_2"], ns=(0, 1))  # and a modification time that surely differs
    code, result, _ = run(paths, consent, home)
    assert code == 2
    refused(result, "binding_mismatch", "binding", "reference_2")
    assert reads == []


def test_file_changed_during_model_load_is_refused_after_the_snapshot(folder: Path, home: str) -> None:
    paths = generated_files(folder)
    consent = write_consent(folder, consent_document(paths))
    backend = StandInBackend()
    factory = Factory(backend, during=lambda: os.utime(paths["query"], ns=(0, 1)))
    code, result, _ = run(paths, consent, home, factory=factory)
    assert code == 2
    refused(result, "binding_mismatch", "file_check", "query")
    assert backend.calls == 0


def test_symbolic_link_path_is_refused_before_reading(folder: Path, home: str, reads: list[str]) -> None:
    paths = generated_files(folder)
    consent = write_consent(folder, consent_document(paths))
    link = folder / "link.wav"
    os.symlink(paths["query"], link)
    paths["query"] = str(link)
    code, result, _ = run(paths, consent, home)
    assert code == 2
    refused(result, "path_symlink", "binding", "query")
    assert reads == []


# --- reused file check -----------------------------------------------------------------------------------------------


def test_generated_duplicate_content_is_refused_by_the_file_check(folder: Path, home: str) -> None:
    paths = generated_files(folder)
    paths["query"] = write(folder / "query.wav", Path(paths["reference_1"]).read_bytes())
    factory = Factory()
    code, result, _ = run(paths, write_consent(folder, consent_document(paths)), home, factory=factory)
    assert code == 2
    refused(result, "duplicate_content", "file_check", "query")
    assert factory.backend.calls == 0


@pytest.mark.parametrize(("content", "code"), [
    (b"RIFX" + bytes(100_000), "not_riff_wave"),  # inside the size bounds, so the header is what refuses it
    (wav(pcm(3, 3500), after_data=b"LIST\x04\x00\x00\x00name"), "trailing_bytes"),
    (wav(pcm(3, 3500), channels=2), "format_unsupported"),
])
def test_corrupt_or_non_canonical_file_is_refused_by_the_file_check(folder: Path, home: str, content: bytes,
                                                                    code: str) -> None:
    paths = generated_files(folder)
    paths["query"] = write(folder / "query.wav", content)
    factory = Factory()
    exit_code, result, _ = run(paths, write_consent(folder, consent_document(paths)), home, factory=factory)
    assert exit_code == 2
    refused(result, code, "file_check", "query")
    assert factory.backend.calls == 0


# --- revocation and expiry during the run ----------------------------------------------------------------------------


def test_consent_revoked_during_model_load_stops_before_the_audio_is_read(folder: Path, home: str,
                                                                          reads: list[str]) -> None:
    paths = generated_files(folder)
    consent = write_consent(folder, consent_document(paths))
    code, result, _ = run(paths, consent, home, factory=Factory(during=lambda: os.remove(consent)))
    assert code == 2
    refused(result, "consent_revoked", "file_check")
    assert reads == []
    assert all(Path(p).exists() for p in paths.values())  # the originals are never deleted


def test_consent_edited_during_embedding_stops_before_the_next_embedding(folder: Path, home: str) -> None:
    paths = generated_files(folder)
    consent = write_consent(folder, consent_document(paths))
    backend = StandInBackend(during=lambda: Path(consent).write_text('{"revoked": true}'), on_call=1)
    code, result, raw = run(paths, consent, home, factory=Factory(backend))
    assert code == 2
    refused(result, "consent_revoked", "embedding")
    assert backend.calls == 1 and "similarity" not in raw


def test_consent_expiring_before_output_publishes_no_similarity(folder: Path, home: str) -> None:
    paths = generated_files(folder)
    clock = Clock()

    def expire() -> None:
        clock.now = NOW + timedelta(minutes=9)

    backend = StandInBackend(during=expire, on_call=3)
    code, result, raw = run(paths, write_consent(folder, consent_document(paths)), home, factory=Factory(backend),
                            clock=clock)
    assert code == 2
    refused(result, "consent_expired", "output")
    assert backend.calls == 3 and "similarity" not in raw


# --- model and embedding refusals ------------------------------------------------------------------------------------


def test_model_refusal_is_reported_without_reading_audio(folder: Path, home: str, reads: list[str]) -> None:
    paths = generated_files(folder)
    factory = Factory(error=VoiceEmbeddingConfigError("embedding model SHA-256 does not match the expected digest"))
    code, result, _ = run(paths, write_consent(folder, consent_document(paths)), home, factory=factory)
    assert code == 2
    refused(result, "model_refused", "model")
    assert reads == []


def test_silent_file_is_refused_by_the_embedding_guard(folder: Path, home: str) -> None:
    paths = generated_files(folder)
    paths["reference_1"] = write(folder / "ref-a.wav", wav(bytes(2 * 16_000 * 4)))
    code, result, raw = run(paths, write_consent(folder, consent_document(paths)), home)
    assert code == 2
    refused(result, "embedding_refused", "embedding", "reference_1")
    assert "similarity" not in raw


def test_unexpected_file_system_error_reports_no_path(folder: Path, home: str, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture) -> None:
    paths = generated_files(folder)
    consent = write_consent(folder, consent_document(paths))
    original = os.lstat

    def failing(path: Any, *args: Any, **kwargs: Any) -> Any:
        if str(path) == str(folder):
            raise PermissionError(13, "denied", str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", failing)
    code, result, raw = run(paths, consent, home)
    assert code == 2
    assert result == {"ok": False, "code": "io_error", "stage": None, "role": None}
    assert str(folder) not in raw + capsys.readouterr().err
