"""SYNTHETIC-only tests for the offline pilot intake (scripts/voice_pilot_intake_smoke.py, Issue #66).

``prepare`` builds a disposable archive in a NEW owner-only scratch root from three generated WAVs (two reference
recordings and a separate query), with the real intake route, the real ffmpeg streaming worker with writer
commitments, the offline fake provider and a single-slot stand-in diarizer. The end-to-end test then runs the
existing operator CLI against it (``init``, ``authorize-retention``, two ``enroll`` steps, a review-only
``candidate`` and ``revoke-consent``) with the test-only stand-in embedding backend of the enrollment tests. The
script has no delete path; the tests check that it leaves every root in place. Every network socket is refused while
the intake runs. No real voice, model, key or provider call is used, and nothing here measures recognition quality.
"""

from __future__ import annotations

import importlib.util
import json
import os
import socket
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

if os.environ.get("AGENTCH_REQUIRE_VOICE_REFERENCES") == "1":
    import cryptography.hazmat.primitives.ciphers.aead  # noqa: F401  (fail, never skip, when required)
else:
    pytest.importorskip("cryptography.hazmat.primitives.ciphers.aead")

from test_voice_reference_enrollment import SyntheticVoiceBackend  # noqa: E402

from agentch import cli  # noqa: E402
from agentch.timeutil import utc_now  # noqa: E402
from agentch.voice_reference_pilot import PilotDependencies  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "voice_pilot_intake_smoke.py"
CONSENT = "vrc_" + "e1" * 16
REF_1 = "vrr_" + "e2" * 16
REF_2 = "vrr_" + "e3" * 16
STOP = "vst_" + "e4" * 16
PLACEHOLDER_SHA256 = "cd" * 32


def _load_intake() -> Any:
    spec = importlib.util.spec_from_file_location("voice_pilot_intake_smoke", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


intake = _load_intake()


@pytest.fixture
def base(tmp_path: Path) -> Path:
    return Path(os.path.realpath(tmp_path))  # macOS: /private/var/..., never a symbolic link


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuses every IPv4/IPv6 connect, bind and listen in this process (local socket pairs stay allowed)."""

    def guard(original: Any) -> Any:
        def guarded(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
            if self.family in (socket.AF_INET, socket.AF_INET6):
                raise AssertionError("the intake must not open a network socket")
            return original(self, *args, **kwargs)
        return guarded

    for name in ("connect", "connect_ex", "bind", "listen"):
        monkeypatch.setattr(socket.socket, name, guard(getattr(socket.socket, name)))


def run_intake(*argv: str, env: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    printed: list[str] = []
    code = intake.main(list(argv), env={} if env is None else env, emit=printed.append)
    assert len(printed) == 1
    return code, json.loads(printed[0])


def _rows(db_path: Path, sql: str, *params: object) -> list[tuple]:
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute(sql, params).fetchall()


def _mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


# --- end to end ------------------------------------------------------------------------------------------------------


def test_prepare_feeds_the_operator_pilot_and_leaves_the_root_in_place(
    base: Path, no_network: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    root = base / "scratch"
    # Production-looking variables must have no effect: settings come only from the scratch root.
    hostile_env = {"AGENTCH_DATA_DIR": str(base / "elsewhere"), "AGENTCH_TRANSCRIPTION_PROVIDER": "openai",
                   "OPENAI_API_KEY": "sk-test-not-a-real-key"}
    code, prepared = run_intake("prepare", "--scratch-root", str(root), "--synthetic-only",
                                "--embedding-model-path", str(base / "never-opened" / "speaker.onnx"),
                                "--embedding-model-sha256", PLACEHOLDER_SHA256, env=hostile_env)
    assert code == 0 and prepared["code"] == "prepared", prepared
    assert os.listdir(base) == ["scratch"], "nothing may be written beside the scratch root"
    assert intake.PERSON_NAME not in json.dumps(prepared)

    # Owner-only layout with separate archive, store, witness, key and config domains.
    assert _mode(root) == 0o700
    for relative in intake.PRIVATE_DIRS:
        assert _mode(root / relative) == 0o700, relative
    for relative in (intake.MANIFEST_NAME, intake.CONFIG_FILE):
        assert _mode(root / relative) == 0o600, relative
    manifest = json.loads((root / intake.MANIFEST_NAME).read_text())
    assert (manifest["status"], manifest["synthetic_only"], manifest["scratch_root"]) == ("prepared", True, str(root))
    config = json.loads((root / intake.CONFIG_FILE).read_text())
    assert config["archive_data_dir"] == str(root / intake.ARCHIVE_DIR)
    assert config["embedding_model"] == {"path": str(base / "never-opened" / "speaker.onnx"),
                                         "sha256": PLACEHOLDER_SHA256}

    # Grants only: two linked reference slots with one active intent each; the query is neither linked nor granted.
    db_path = root / intake.ARCHIVE_DIR / "agentch.sqlite3"
    refs = [prepared["references"][key]["recording_id"] for key in intake.REFERENCE_KEYS]
    query = prepared["query"]
    assert len(set(refs + [query["recording_id"]])) == 3
    assert sorted(_rows(db_path, "SELECT recording_id, person_id FROM recording_speaker_people")) == sorted(
        (rid, prepared["person_id"]) for rid in refs)
    assert sorted(_rows(db_path, "SELECT recording_id FROM voice_reference_intents WHERE ended_reason IS NULL")) == \
        sorted((rid,) for rid in refs)
    assert _rows(db_path, "SELECT COUNT(*) FROM voice_reference_intents") == [(2,)]
    assert _rows(db_path, "SELECT COUNT(*), COUNT(revoked_at_ms) FROM api_tokens") == [(2, 2)]
    assert _rows(db_path, "SELECT COUNT(*) FROM chunk_block_commitments") == [(3,)]
    assert {row[0] for row in _rows(db_path, "SELECT status FROM jobs")} == {"succeeded"}

    # The existing operator CLI, step by step, on the prepared root.
    monkeypatch.setenv("AGENTCH_DATA_DIR", str(root / intake.ARCHIVE_DIR))
    monkeypatch.setenv("AGENTCH_VOICE_REFERENCE_INTENTS_ENABLED", "1")
    deps = PilotDependencies(backend_factory=lambda model: SyntheticVoiceBackend())

    def pilot(action: str, *argv: str) -> tuple[int, dict[str, Any]]:
        capsys.readouterr()
        exit_code = cli.main(["voice-reference-pilot", action, "--config", str(root / intake.CONFIG_FILE), *argv],
                             voice_pilot_dependencies=deps)
        return exit_code, json.loads(capsys.readouterr().out)

    assert pilot("init", "--create-key")[1]["code"] == "initialized"
    assert _mode(root / intake.KEY_FILE) == 0o600
    first_intent = prepared["references"]["reference_1"]["intent_id"]
    expires = (utc_now() + timedelta(days=20)).isoformat()
    assert pilot("authorize-retention", "--consent-id", CONSENT, "--person-id", prepared["person_id"],
                 "--intent", first_intent, "--confirm-intent", first_intent, "--expires-at", expires,
                 "--purpose", "retain_reference", "--purpose", "suggest_for_human_review",
                 "--subject-consented")[1]["code"] == "allowed"
    for key, reference_id in (("reference_1", REF_1), ("reference_2", REF_2)):
        intent_id = prepared["references"][key]["intent_id"]
        assert pilot("enroll", "--intent", intent_id, "--confirm-intent", intent_id, "--consent-id", CONSENT,
                     "--reference-id", reference_id)[1]["code"] == "enrolled", key

    query_args = ("--recording-id", query["recording_id"], "--label", query["label"],
                  "--start-cs", str(query["start_cs"]), "--end-cs", str(query["end_cs"]))
    code, proposal = pilot("candidate", *query_args)
    assert code == 0 and proposal["code"] == "candidate", proposal
    assert proposal["candidate_person_id"] == prepared["person_id"]
    assert (proposal["requires_human_confirmation"], proposal["calibrated"]) == (True, False)
    assert _rows(db_path, "SELECT COUNT(*) FROM recording_speaker_people WHERE recording_id = ?",
                 query["recording_id"]) == [(0,)], "a candidate is review-only"

    assert pilot("revoke-consent", "--consent-id", CONSENT, "--confirm-consent", CONSENT,
                 "--stop-id", STOP)[1]["code"] == "consent_revoked"
    assert pilot("candidate", *query_args)[1]["code"] == "no_match"
    # The scratch root is left for manual disposal; pytest's tmp_path removes it here.
    assert os.listdir(base) == ["scratch"]


# --- prepare refusals: nothing is created ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["directory", "archive_file", "symlink"])
def test_prepare_never_reuses_an_existing_path(base: Path, kind: str) -> None:
    root = base / "existing"
    if kind == "directory":
        root.mkdir(mode=0o700)
        (root / "agentch.sqlite3").write_bytes(b"")
    elif kind == "archive_file":
        root.write_bytes(b"SQLite format 3\x00")
    else:
        (base / "target").mkdir()
        root.symlink_to(base / "target")
    before = sorted(os.listdir(base))
    assert run_intake("prepare", "--scratch-root", str(root), "--synthetic-only") == (
        2, {"ok": False, "code": "scratch_root_exists"})
    assert sorted(os.listdir(base)) == before


def test_prepare_requires_the_synthetic_only_acknowledgement(base: Path) -> None:
    assert run_intake("prepare", "--scratch-root", str(base / "scratch")) == (
        2, {"ok": False, "code": "synthetic_only_required"})
    assert os.listdir(base) == []


def test_prepare_accepts_no_audio_input(base: Path) -> None:
    with pytest.raises(SystemExit):
        intake.main(["prepare", "--scratch-root", str(base / "scratch"), "--synthetic-only",
                     "--wav", str(base / "clip.wav")], env={}, emit=lambda line: None)
    assert os.listdir(base) == []


def test_prepare_refuses_unsafe_scratch_paths(base: Path) -> None:
    (base / "real").mkdir()
    (base / "link").symlink_to(base / "real")
    for raw in ("relative/scratch", str(base / "real") + "/../scratch", str(base / "link" / "scratch"),
                str(base / "missing-parent" / "scratch"), "/"):
        code, result = run_intake("prepare", "--scratch-root", raw, "--synthetic-only")
        assert (code, result["code"]) == (2, "scratch_root_invalid"), raw
    assert sorted(os.listdir(base)) == ["link", "real"] and os.listdir(base / "real") == []


@pytest.mark.parametrize("data_dir", ["", "scratch/data"])
def test_prepare_refuses_a_scratch_root_overlapping_agentch_data_dir(base: Path, data_dir: str) -> None:
    root = base / "scratch"
    configured = str(base / data_dir) if data_dir else str(base)
    assert run_intake("prepare", "--scratch-root", str(root), "--synthetic-only",
                      env={"AGENTCH_DATA_DIR": configured}) == (2, {"ok": False, "code": "scratch_overlaps_archive"})
    assert not root.exists()


@pytest.mark.parametrize("extra", [
    ("--embedding-model-path", "/models/speaker.onnx"),
    ("--embedding-model-sha256", PLACEHOLDER_SHA256),
    ("--embedding-model-path", "models/speaker.onnx", "--embedding-model-sha256", PLACEHOLDER_SHA256),
])
def test_embedding_model_flags_come_as_a_valid_pair(base: Path, extra: tuple[str, ...]) -> None:
    assert run_intake("prepare", "--scratch-root", str(base / "scratch"), "--synthetic-only", *extra) == (
        2, {"ok": False, "code": "embedding_model_invalid"})
    assert os.listdir(base) == []


@pytest.mark.parametrize(("recordings", "code"), [
    ({"reference_1": b"", "reference_2": b""}, "recordings_invalid"),
    ({"reference_1": b"", "reference_2": b"", "query": b"", "extra": b""}, "recordings_invalid"),
    ({key: intake.synthetic_wav(seed + 1) for key, seed in intake.RECORDING_SEEDS.items()},
     "recordings_not_synthetic"),
])
def test_prepare_accepts_only_its_own_generated_recordings(
    base: Path, recordings: dict[str, bytes], code: str,
) -> None:
    with pytest.raises(intake.IntakeRefused) as refused:
        intake.prepare(str(base / "scratch"), env={}, recordings=recordings)
    assert refused.value.code == code
    assert os.listdir(base) == [], "a refusal creates nothing"


@pytest.mark.parametrize("umask", [0o000, 0o022, 0o077])
def test_scratch_root_mode_is_exactly_0700_whatever_the_umask(base: Path, umask: int) -> None:
    previous = os.umask(umask)
    try:
        root = intake.create_scratch_root(str(base / "scratch"), {})
    finally:
        os.umask(previous)
    assert _mode(root) == 0o700


# --- no automatic deletion -------------------------------------------------------------------------------------------


def test_there_is_no_cleanup_command_and_a_foreign_root_is_untouched(base: Path) -> None:
    """A directory that looks like an intake root (manifest naming it) is still never deleted by the script."""
    root = base / "scratch"
    root.mkdir(mode=0o700)
    intake._write_private_json(root / intake.MANIFEST_NAME, {
        "format": intake.MANIFEST_FORMAT, "intake_id": "vpi_" + "0" * 32, "scratch_root": str(root)})
    (root / "unexpected.txt").write_text("keep")
    with pytest.raises(SystemExit):
        intake.main(["cleanup", "--scratch-root", str(root), "--confirm-scratch-root", str(root)],
                    env={}, emit=lambda line: None)
    assert set(os.listdir(root)) == {intake.MANIFEST_NAME, "unexpected.txt"}


def test_a_failed_prepare_leaves_the_half_prepared_root_for_manual_disposal(
    base: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_ingest(*args: Any, **kwargs: Any) -> dict[str, str]:
        raise intake.SmokeFailure("synthetic failure for the test")

    monkeypatch.setattr(intake, "_ingest", failing_ingest)
    root = base / "scratch"
    assert run_intake("prepare", "--scratch-root", str(root), "--synthetic-only") == (
        1, {"ok": False, "code": "smoke_failed"})
    manifest = json.loads((root / intake.MANIFEST_NAME).read_text())
    assert (manifest["status"], manifest["scratch_root"]) == ("preparing", str(root))
    assert {*intake.PRIVATE_DIRS, intake.MANIFEST_NAME} <= set(os.listdir(root))
