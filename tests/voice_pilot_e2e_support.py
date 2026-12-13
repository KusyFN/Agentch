"""SYNTHETIC-only, in-process run of one complete isolated operator pilot (Issue #66).

This connects the two existing halves without re-implementing either:

1. **Generated files.** The three synthetic WAVs of the intake (``voice_pilot_intake_smoke.synthetic_wav``) are
   written as files into ``inputs/`` of a NEW temporary directory that this run creates and owns.
2. **File check.** ``voice_pilot_file_check.snapshot_roles`` checks the files by their bytes and their roles (two
   references, one query; no shared file or content) and keeps the exact bytes that passed in memory.
3. **Intake.** ``voice_pilot_intake_smoke.prepare`` uploads exactly those bytes (no path is opened again) into a
   scratch archive below the temporary directory, through the real intake route and the real ffmpeg worker with WAV
   writer commitments, the offline fake provider and the single-slot stand-in diarizer. ``prepare`` refuses any
   bytes that are not the generated WAV of their role, so no other audio can enter here.
4. **Operator steps.** The functions behind ``agentch voice-reference-pilot`` (``agentch.voice_reference_pilot``)
   run with settings built explicitly for the scratch archive: ``init`` with a new key, one retention consent for
   the placeholder person, enrollment of both granted references, a review-only ``candidate`` for the separate
   holdout query (never linked and never granted), ``revoke-consent``, and ``candidate`` again, which must find no
   suggestion. The CLI dispatcher itself is not used because it reads ``Settings.from_env()``; calling the same
   functions keeps the run detached from ``AGENTCH_DATA_DIR`` and every other production setting.
5. **Disposal.** The temporary directory is removed at the end, also after a refusal or an exception, but only if it
   is still the same directory this run created (device and inode kept in memory, not in an editable manifest),
   holds only ``inputs`` and ``scratch`` at the top, and no entry on a different filesystem below it. Otherwise it is left in place
   and the result says ``disposed: False``. Nothing outside it is ever deleted.

There is no command line: the embedding backend must be injected (``backend_factory``), and the only caller is
``tests/test_voice_pilot_e2e.py`` with the test-only stand-in backend. The pilot config names a model path below the
temporary directory that is never created, so the production extractor could not load anything. No real voice,
model, key, credential, provider, DNS lookup or socket is used, and nothing here measures recognition quality.

The result (:class:`PilotRunResult`) holds fixed codes, stage names, durations and counts only: no path, file name,
id, person name, hash, key or audio.
"""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

from agentch import voice_reference_pilot as pilot
from agentch.config import Settings
from agentch.db import connect_existing
from agentch.timeutil import Clock, to_ms, utc_now
from agentch.voice_query_span import QuerySpan
from agentch.voice_reference_eligibility import PURPOSE_RETAIN_REFERENCE, PURPOSE_SUGGEST_FOR_HUMAN_REVIEW
from scripts import voice_pilot_file_check as file_check
from scripts import voice_pilot_intake_smoke as intake

OWNED_DIR_PREFIX = "agentch-voice-pilot-e2e-"
INPUTS_DIR = "inputs"
SCRATCH_DIR = "scratch"
OWNED_TOP_LEVEL = frozenset({INPUTS_DIR, SCRATCH_DIR})
# The pilot refuses enrollment without an embedding model entry. The backend is injected, so this path below the
# owned directory is never created and its recorded SHA-256 is a placeholder that matches no file.
UNUSED_MODEL_RELPATH = "no-model/not-loaded.onnx"
UNUSED_MODEL_SHA256 = "0" * 64
CONSENT_DAYS = 20  # well inside the store's consent bounds; the run ends long before
# The file check's roles and the intake's recording keys are the same three names (reference_1, reference_2, query);
# the run passes each checked role's bytes under that name, and a test pins the equality.

Stage = Literal["file_check", "intake", "pilot", "complete"]


@dataclass(frozen=True)
class PilotRunResult:
    """Outcome of one run. ``stage`` is where the run stopped ("complete" on success); ``code`` is a fixed code.

    ``suggestion_*`` are the ``candidate`` codes for the holdout query before and after the revocation (None when not
    reached). ``holdout_untouched`` is True when the query recording still has no person link and no intent after
    each candidate (None when not reached). ``disposed`` reports whether the owned temporary directory was removed.
    """

    ok: bool
    stage: Stage
    code: str
    durations_ms: Mapping[str, int]
    references_enrolled: int
    suggestion_before_revocation: str | None
    suggestion_after_revocation: str | None
    holdout_untouched: bool | None
    disposed: bool


@dataclass(frozen=True)
class OwnedTempDir:
    """A directory this run created. Device and inode tell it apart from anything put at the same path later."""

    path: Path
    device: int
    inode: int


class _StepFailed(Exception):
    """A stage did not reach its expected fixed code. ``code`` is fixed and holds no id or path."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass
class _Progress:
    stage: Stage = "file_check"
    durations_ms: dict[str, int] = field(default_factory=dict)
    references_enrolled: int = 0
    suggestion_before_revocation: str | None = None
    suggestion_after_revocation: str | None = None
    holdout_untouched: bool | None = None


# --- owned temporary directory ---------------------------------------------------------------------------------------


def create_owned_temp_dir(parent: Path) -> OwnedTempDir:
    """Creates a NEW 0700 directory below ``parent`` (absolute, existing, no symbolic link in it)."""
    if not parent.is_absolute() or os.path.realpath(parent) != str(parent) or not parent.is_dir():
        raise ValueError("the parent of the owned temporary directory must be an existing absolute directory without "
                         "symbolic links (on macOS use the /private/... form)")
    path = Path(tempfile.mkdtemp(prefix=OWNED_DIR_PREFIX, dir=parent))  # mode 0700, a fresh unique name
    info = os.lstat(path)
    return OwnedTempDir(path=path, device=info.st_dev, inode=info.st_ino)


def dispose_owned_temp_dir(owned: OwnedTempDir) -> bool:
    """Removes the owned directory if it is still the one created and holds only expected entries. True if removed.

    Refuses (and leaves everything in place) when the path names another directory or a link, when an unexpected
    top-level entry appeared, or when something below it lives on another device (a mount point).
    """
    try:
        info = os.lstat(owned.path)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != (owned.device, owned.inode):
        return False
    if info.st_uid != os.getuid() or not set(os.listdir(owned.path)) <= OWNED_TOP_LEVEL:
        return False
    for directory, subdirectories, files in os.walk(owned.path):  # does not descend into linked directories
        for name in (*subdirectories, *files):
            if os.lstat(os.path.join(directory, name)).st_dev != owned.device:
                return False
    try:
        shutil.rmtree(owned.path)
    except OSError:
        return False  # reported as disposed=False; whatever is left stays for the operator
    return True


# --- stages ----------------------------------------------------------------------------------------------------------


def _write_generated_inputs(inputs_dir: Path, seeds: Mapping[str, int]) -> dict[str, str]:
    """Writes one generated WAV per role as a new 0600 file and returns the absolute path per role."""
    os.mkdir(inputs_dir, 0o700)
    paths = {}
    for role, seed in seeds.items():
        path = inputs_dir / f"{role}.wav"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as file:
            file.write(intake.synthetic_wav(seed))
        paths[role] = str(path)
    return paths


def _holdout_untouched(settings: Settings, query_recording_id: str) -> bool:
    """True if the query recording has no person link and no voice reference intent."""
    with closing(connect_existing(settings.db_path)) as conn:
        linked = conn.execute("SELECT COUNT(*) FROM recording_speaker_people WHERE recording_id = ?",
                              (query_recording_id,)).fetchone()[0]
        granted = conn.execute("SELECT COUNT(*) FROM voice_reference_intents WHERE recording_id = ?",
                               (query_recording_id,)).fetchone()[0]
    return linked == 0 and granted == 0


def _expect(result: Mapping[str, Any], code: str) -> None:
    if result.get("code") != code:
        raise _StepFailed(str(result.get("code")))


def _new_id(prefix: str) -> str:
    return prefix + os.urandom(16).hex()  # the same form as `voice-reference-pilot new-id`


def _operator_steps(root: Path, prepared: Mapping[str, Any], backend_factory: pilot.BackendFactory, clock: Clock,
                    progress: _Progress) -> None:
    """init, consent, two enrollments, review-only candidate, revocation, candidate again: each must reach its code.

    ``subject_consented=True`` stands for the placeholder person of the synthetic archive only. A real run needs the
    subject's explicit, recorded consent before this flag may be given.
    """
    settings = intake.intake_settings(root / intake.ARCHIVE_DIR)
    config = pilot.load_pilot_config(root / intake.CONFIG_FILE, settings)
    deps = pilot.PilotDependencies(clock=clock, backend_factory=backend_factory)
    person_id = prepared["person_id"]
    consent_id = _new_id("vrc_")

    _expect(pilot.initialize(config, settings, deps, create_key=True), "initialized")
    first_intent = prepared["references"]["reference_1"]["intent_id"]
    _expect(pilot.authorize_retention(
        config, settings, deps, consent_id=consent_id, person_id=person_id, intent_id=first_intent,
        confirm_intent_id=first_intent, expires_at_ms=to_ms(clock() + timedelta(days=CONSENT_DAYS)),
        purposes=frozenset({PURPOSE_RETAIN_REFERENCE, PURPOSE_SUGGEST_FOR_HUMAN_REVIEW}), subject_consented=True,
    ), "allowed")
    for key in intake.REFERENCE_KEYS:
        intent_id = prepared["references"][key]["intent_id"]
        _expect(pilot.enroll(config, settings, deps, intent_id=intent_id, confirm_intent_id=intent_id,
                             consent_id=consent_id, reference_id=_new_id("vrr_")), "enrolled")
        progress.references_enrolled += 1

    holdout = prepared["query"]
    query = QuerySpan(holdout["recording_id"], holdout["label"], holdout["start_cs"], holdout["end_cs"])
    before = pilot.candidate(config, settings, deps, query=query)
    progress.suggestion_before_revocation = before["code"]
    _expect(before, "candidate")
    if before["candidate_person_id"] != person_id or before["requires_human_confirmation"] is not True:
        raise _StepFailed("candidate_unexpected")
    progress.holdout_untouched = _holdout_untouched(settings, holdout["recording_id"])
    if not progress.holdout_untouched:
        raise _StepFailed("holdout_touched")

    _expect(pilot.revoke_consent(config, deps, consent_id=consent_id, confirm_consent_id=consent_id,
                                 stop_id=_new_id("vst_")), "consent_revoked")
    after = pilot.candidate(config, settings, deps, query=query)
    progress.suggestion_after_revocation = after["code"]
    _expect(after, "no_match")
    progress.holdout_untouched = _holdout_untouched(settings, holdout["recording_id"])
    if not progress.holdout_untouched:
        raise _StepFailed("holdout_touched")


def _run_stages(owned: Path, backend_factory: pilot.BackendFactory, env: Mapping[str, str], clock: Clock,
                seeds: Mapping[str, int], progress: _Progress) -> str:
    """Runs every stage and returns the final fixed code; a refusal is raised with its fixed code."""
    paths = _write_generated_inputs(owned / INPUTS_DIR, seeds)
    snapshot = file_check.snapshot_roles([paths["reference_1"], paths["reference_2"]], [paths["query"]])
    progress.durations_ms = {item.role: item.duration_ms for item in snapshot.files}

    # Archive registration starts here. Everything before it touched only the owned inputs directory.
    progress.stage = "intake"
    root = owned / SCRATCH_DIR
    prepared = intake.prepare(
        str(root), embedding_model=(str(owned / UNUSED_MODEL_RELPATH), UNUSED_MODEL_SHA256), clock=clock, env=env,
        recordings={role: snapshot.content[role] for role in intake.RECORDING_SEEDS},
    )

    progress.stage = "pilot"
    _operator_steps(root, prepared, backend_factory, clock, progress)
    progress.stage = "complete"
    return "pilot_completed"


def run_synthetic_pilot(parent: Path, backend_factory: pilot.BackendFactory, *, env: Mapping[str, str],
                        clock: Clock = utc_now, seeds: Mapping[str, int] | None = None) -> PilotRunResult:
    """Runs the whole synthetic pilot in a new owned directory below ``parent`` and disposes of that directory.

    ``env`` is read only by the intake, to refuse a scratch root overlapping ``AGENTCH_DATA_DIR``; no setting comes
    from it. ``seeds`` (per role) exists for refusal tests; the intake accepts only its own seeds. A known refusal
    is returned as a result; any other exception propagates after the disposal attempt.
    """
    owned = create_owned_temp_dir(parent)
    progress = _Progress()
    try:
        try:
            code = _run_stages(owned.path, backend_factory, env, clock,
                               intake.RECORDING_SEEDS if seeds is None else seeds, progress)
        except (file_check.FileCheckRefused, intake.IntakeRefused, pilot.PilotRefused, _StepFailed) as refused:
            code = refused.code
        except intake.SmokeFailure:
            code = "smoke_failed"
    finally:
        disposed = dispose_owned_temp_dir(owned)
    if progress.stage == "complete" and not disposed:
        code = "disposal_refused"  # every pilot step passed, but the run is not done until its directory is gone
    return PilotRunResult(
        ok=progress.stage == "complete" and disposed, stage=progress.stage, code=code,
        durations_ms=dict(progress.durations_ms),
        references_enrolled=progress.references_enrolled,
        suggestion_before_revocation=progress.suggestion_before_revocation,
        suggestion_after_revocation=progress.suggestion_after_revocation,
        holdout_untouched=progress.holdout_untouched, disposed=disposed,
    )
