"""SYNTHETIC-only, offline intake for the voice reference pilot (Issue #66): prepares a disposable scratch archive.

This is the first half of a later real-voice measurement: it shows that a brand-new, owner-only scratch root can hold
an archive with exactly the shape the operator pilot (``agentch voice-reference-pilot``) needs, built by the existing
tested ingestion path. It does NOT accept real audio, fetch a model, measure recognition or run any pilot step.

``prepare --scratch-root DIR --synthetic-only``
  * DIR must not exist yet (an existing directory or archive is refused, never reused); its parent must exist. DIR
    must be absolute and free of symbolic links. DIR is created with mode 0700 and everything is written below it.
  * Settings are built explicitly for ``DIR/archive``. No environment variable is read for them, so there is no
    fallback to ``AGENTCH_DATA_DIR``, a production path or a provider key. ``AGENTCH_DATA_DIR`` is read only to refuse
    a DIR that overlaps it.
  * Three generated WAV files (sine tones over faint noise; ``synthetic_wav``) are uploaded through the real intake
    route of ``create_app`` behind an in-process ``TestClient`` (no socket, no listener) and processed by the real
    worker with ffmpeg decoding, streaming chunks and WAV writer commitments on. Only two parts are replaced: the
    transcription provider is the offline ``FakeTranscriptionProvider`` and the diarizer is ``SingleSlotDiarizer``,
    which puts every segment in slot ``A``.
  * Grants (archive side only): one placeholder person is linked to slot ``A`` of the two reference recordings, and
    one voice reference intent is granted for each, separately, through the admin routes. The query recording gets
    no link and no intent.
  * The throwaway ingest and admin tokens are revoked before the command ends and are never printed or stored.
  * A pilot config (mode 0600) names separate store, witness and key directories under DIR. ``init``, retention
    consent, enrollment, candidates and revocation stay separate, explicit steps of the existing pilot CLI.
  * A manifest (``voice-pilot-intake.json``, mode 0600) records ids, spans and the layout. It is written first with
    ``"status": "preparing"``, so a half-prepared root is recognizable; ``"prepared"`` is written last.

Nothing is ever deleted by this script. There is deliberately no cleanup command: an automatic recursive delete
would have to trust an editable manifest and the current contents of DIR. The operator disposes of the dedicated
scratch root by hand, as described in docs/voice-pilot-intake.md.

The command prints one JSON object (ids, fixed codes and relative paths only). Exit 0: done; 2: refused, with
nothing created; 1: a smoke check failed (the half-prepared root stays for manual disposal).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import wave
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from agentch.api import create_app
from agentch.audio import FfmpegDecoder, PcmAudio, max_samples_for_duration
from agentch.auth import create_token, revoke_token
from agentch.config import Settings
from agentch.db import connect, init_db
from agentch.diarization import SegmentSpan
from agentch.providers import ChunkContext, FakeTranscriptionProvider, TranscriptionResult, TranscriptSegment
from agentch.storage import AudioStore
from agentch.streaming_chunks import FfmpegBlockSource
from agentch.timeutil import Clock, to_ms, utc_now
from agentch.worker import Worker

MANIFEST_FORMAT = "agentch.voice-pilot-intake.v1"
MANIFEST_NAME = "voice-pilot-intake.json"
PILOT_CONFIG_FORMAT = "agentch.voice-reference-pilot.v1"  # agentch.voice_reference_pilot.CONFIG_FORMAT
# Relative layout below the scratch root. The pilot requires the archive, store, witness and key directories to be
# pairwise separate; each "-domain" directory is the existing parent in which the pilot's `init` creates its own
# 0700 directory.
ARCHIVE_DIR = "archive"
STORE_DIR = "store-domain/store"
WITNESS_DIR = "witness-domain/witness"
KEY_FILE = "key-domain/key/pilot.key"
CONFIG_FILE = "config/pilot.json"
PRIVATE_DIRS = (ARCHIVE_DIR, "store-domain", "witness-domain", "key-domain", "config")
KEY_ID = "intake-key-1"
PERSON_NAME = "Synthetic Intake Voice"  # placeholder, never a real person
SLOT = "A"
TEXT = "合成音声の発言です。"

SAMPLE_RATE = 16_000
VOICE_HZ = 220.0
# One 6 s tone region between short silences -> one chunk, one segment, slot A. Distinct noise seeds give distinct
# bytes, so the intake's content de-duplication keeps three separate recordings.
WAV_LAYOUT: tuple[tuple[int, float | None], ...] = ((1000, None), (6000, VOICE_HZ), (1000, None))
RECORDING_SEEDS = {"reference_1": 6601, "reference_2": 6602, "query": 6603}
REFERENCE_KEYS = ("reference_1", "reference_2")
SPAN_OFFSET_CS = 10  # the span starts this far inside the segment
SPAN_CS = 400  # 4 s: inside the pilot's 3 to 15 s bounds
MIN_SEGMENT_MS = 5_000  # the span plus its offset and rounding, with margin


class IntakeRefused(Exception):
    """Refused before anything was created. ``code`` is fixed."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class SmokeFailure(AssertionError):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailure(message)


# --- scratch root ----------------------------------------------------------------------------------------------------


def _normalized_absolute(raw: str, what: str) -> Path:
    if not raw or "\x00" in raw or not os.path.isabs(raw):
        raise IntakeRefused("scratch_root_invalid", f"{what} must be an absolute path")
    if os.path.normpath(raw) != raw or raw == os.sep:
        raise IntakeRefused("scratch_root_invalid", f"{what} must be normalized and not the file system root")
    return Path(raw)


def _overlaps(a: Path, b: Path) -> bool:
    return a.is_relative_to(b) or b.is_relative_to(a)


def create_scratch_root(raw: str, env: Mapping[str, str]) -> Path:
    """Creates a NEW owner-only directory. Refuses an existing path, a symbolic link anywhere in the parent chain,
    and any overlap with ``AGENTCH_DATA_DIR`` (read only for this refusal, never as a default)."""
    root = _normalized_absolute(raw, "--scratch-root")
    parent = root.parent
    if os.path.realpath(parent) != str(parent) or not parent.is_dir():
        raise IntakeRefused("scratch_root_invalid", "the parent of --scratch-root must be an existing directory "
                                                    "without symbolic links (on macOS write /private/tmp/...)")
    if os.path.lexists(root):
        raise IntakeRefused("scratch_root_exists", "--scratch-root already exists; the intake never reuses a "
                                                   "directory or an archive")
    configured = env.get("AGENTCH_DATA_DIR", "").strip()
    if configured and _overlaps(root, Path(os.path.realpath(os.path.expanduser(configured)))):
        raise IntakeRefused("scratch_overlaps_archive", "--scratch-root overlaps AGENTCH_DATA_DIR; use a separate "
                                                        "scratch location")
    try:
        os.mkdir(root, 0o700)
    except FileExistsError:
        raise IntakeRefused("scratch_root_exists", "--scratch-root appeared while checking it") from None
    os.chmod(root, 0o700)  # the umask can only remove bits; set the exact mode
    return root


def _write_private_json(path: Path, document: dict[str, Any]) -> None:
    """Writes a new 0600 file next to ``path`` with O_EXCL, then renames it over ``path``."""
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        json.dump(document, file, sort_keys=True, indent=2)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


# --- synthetic inputs ------------------------------------------------------------------------------------------------


def synthetic_wav(seed: int) -> bytes:
    """16 kHz mono 16-bit WAV of WAV_LAYOUT: a sine tone for a voice, faint Gaussian noise everywhere."""
    rng = np.random.default_rng(seed)
    pieces = []
    for duration_ms, hz in WAV_LAYOUT:
        t = np.arange(SAMPLE_RATE * duration_ms // 1000) / SAMPLE_RATE
        tone = 0.3 * np.sin(2 * np.pi * hz * t) if hz is not None else np.zeros(t.size)
        pieces.append(tone + rng.normal(0.0, 0.0003, t.size))
    samples = np.clip(np.round(np.concatenate(pieces) * 32767), -32768, 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(samples.tobytes())
    return buffer.getvalue()


def _placeholder_transcript(context: ChunkContext) -> TranscriptionResult:
    return TranscriptionResult(segments=(TranscriptSegment(0, context.duration_ms, TEXT),))


class SingleSlotDiarizer:
    """SYNTHETIC stand-in diarizer: every segment belongs to one anonymous cluster, so each recording has slot A.

    The generated WAVs hold one voice each; a real diarizer and its model are out of scope for this intake.
    """

    name = "synthetic-single-slot"

    def assign(self, pcm: PcmAudio, segments: Sequence[SegmentSpan]) -> list[Hashable | None]:
        return ["synthetic-voice"] * len(segments)


# --- archive preparation ---------------------------------------------------------------------------------------------


def intake_settings(archive_dir: Path) -> Settings:
    """Explicit settings for the scratch archive only; nothing is read from the environment."""
    return Settings(data_dir=archive_dir, transcription_provider="fake", wav_block_commitments_enabled=True,
                    voice_reference_intents_enabled=True)


def _worker(settings: Settings, clock: Clock) -> Worker:
    """The worker as agentch.runtime.build_worker composes it, with the offline provider and the stand-in diarizer.

    build_worker cannot be reused: it builds the provider and diarizer from settings and the environment. It also
    passes a whole-recording decoder capped at the diarizer limit; the stand-in diarizer never reads PCM and the
    WAVs last 8 s, so the worker's default (the main decoder) is used for that pass here.
    """
    store = AudioStore(settings.audio_dir)
    store.ensure_layout()
    decoder = FfmpegDecoder(settings.ffmpeg_path, settings.ffmpeg_timeout_seconds, settings.max_audio_duration_seconds)
    return Worker(
        settings=settings, store=store, decoder=decoder,
        provider=FakeTranscriptionProvider(script=_placeholder_transcript), diarizer=SingleSlotDiarizer(),
        clock=clock,
        block_source=FfmpegBlockSource(
            decoder,
            max_samples=max_samples_for_duration(settings.max_audio_duration_seconds),
            idle_timeout_seconds=settings.ffmpeg_idle_timeout_seconds,
            absolute_timeout_seconds=settings.ffmpeg_timeout_seconds,
        ),
    )


class AdminSession:
    """The archive's own HTTP routes, in process. The tokens live only in this object."""

    def __init__(self, client: TestClient, tokens: dict[str, str]) -> None:
        self.client = client
        self._tokens = tokens

    def call(self, method: str, path: str, scope: str, expected: int, **kwargs: Any) -> dict[str, Any]:
        response = self.client.request(method, path, headers={"Authorization": f"Bearer {self._tokens[scope]}"},
                                       **kwargs)
        # The path holds ids only; the response body is not echoed because it may hold the placeholder name.
        check(response.status_code == expected, f"{method} {path}: HTTP {response.status_code} (expected {expected})")
        return response.json()


@contextmanager
def _admin_session(settings: Settings, clock: Clock) -> Iterator[AdminSession]:
    """Issues throwaway ingest and admin tokens, and revokes them when the session ends (also on failure)."""
    now_ms = to_ms(clock())
    with closing(connect(settings.db_path)) as conn:
        issued = {scope: create_token(conn, name=f"voice-pilot-intake-{scope}", scope=scope, now_ms=now_ms)
                  for scope in ("ingest", "admin")}
    try:
        app = create_app(settings, clock=clock, env={})
        with TestClient(app) as client:
            yield AdminSession(client, {scope: plaintext for scope, (_, plaintext) in issued.items()})
    finally:
        with closing(connect(settings.db_path)) as conn:
            for token_id, _ in issued.values():
                revoke_token(conn, token_id, to_ms(clock()))


def _slot_and_segment(settings: Settings, recording_id: str) -> tuple[str, int, int, int]:
    """(speaker id of slot A, segment id, segment start ms, segment end ms) of a one-segment recording."""
    with closing(connect(settings.db_path)) as conn:
        slots = conn.execute("SELECT label, speaker_id FROM recording_speakers WHERE recording_id = ?",
                             (recording_id,)).fetchall()
        segments = conn.execute("SELECT id, start_ms, end_ms, speaker_label FROM segments WHERE recording_id = ?",
                                (recording_id,)).fetchall()
        commitments = conn.execute("SELECT COUNT(*) FROM chunk_block_commitments WHERE recording_id = ?",
                                   (recording_id,)).fetchone()[0]
    check([row[0] for row in slots] == [SLOT], "each synthetic recording must have exactly slot A")
    check(len(segments) == 1 and segments[0][3] == SLOT, "each synthetic recording must have one segment in slot A")
    check(commitments > 0, "the chunk must carry WAV writer commitments")
    segment_id, start_ms, end_ms, _ = segments[0]
    check(end_ms - start_ms >= MIN_SEGMENT_MS, "the segment is too short to hold the span with margin")
    return slots[0][1], segment_id, start_ms, end_ms


def _span_inside(start_ms: int) -> tuple[int, int]:
    start_cs = -(-start_ms // 10) + SPAN_OFFSET_CS  # first whole centisecond inside the segment, plus the offset
    return start_cs, start_cs + SPAN_CS


def _synthetic_recordings(recordings: Mapping[str, bytes] | None) -> dict[str, bytes]:
    """The upload bytes per key. Given bytes must be exactly the generated WAV of that key, so that a caller can hand
    over bytes it has already checked (``voice_pilot_e2e_support.py``) without opening a door for any other audio."""
    if recordings is None:
        return {key: synthetic_wav(seed) for key, seed in RECORDING_SEEDS.items()}
    recordings = dict(recordings)
    if set(recordings) != set(RECORDING_SEEDS):
        raise IntakeRefused("recordings_invalid", f"recordings must be given for exactly {sorted(RECORDING_SEEDS)}")
    for key, seed in RECORDING_SEEDS.items():
        if type(recordings[key]) is not bytes or recordings[key] != synthetic_wav(seed):
            raise IntakeRefused("recordings_not_synthetic", f"{key}: only the generated synthetic WAV is accepted")
    return recordings


def _ingest(session: AdminSession, settings: Settings, clock: Clock, uploads: Mapping[str, bytes]) -> dict[str, str]:
    recorded_at = (clock() - timedelta(hours=1)).isoformat()
    recording_ids = {}
    for key in RECORDING_SEEDS:
        body = session.call("POST", "/v1/audio/transcriptions", "ingest", 202,
                            data={"model": "whisper-1", "recorded_at": recorded_at},
                            files={"file": (f"synthetic-{key}.wav", uploads[key], "audio/wav")})
        recording_ids[key] = body["agentch"]["recording_id"]
    check(len(set(recording_ids.values())) == len(RECORDING_SEEDS), "the three uploads must be distinct recordings")
    worker = _worker(settings, clock)
    try:
        processed = 0
        while worker.run_once():
            processed += 1
            check(processed <= len(RECORDING_SEEDS), "the worker did not settle")
    finally:
        worker.close()
    return recording_ids


def _grant_references(session: AdminSession, settings: Settings, recording_ids: dict[str, str]) -> tuple[str, dict]:
    """Links the placeholder person to slot A of each reference recording and grants one intent per recording."""
    person = session.call("POST", "/v1/admin/people", "admin", 201, json={"display_name": PERSON_NAME})
    intents = {}
    for key in REFERENCE_KEYS:
        recording_id = recording_ids[key]
        speaker_id, segment_id, start_ms, _ = _slot_and_segment(settings, recording_id)
        session.call("PUT", f"/v1/admin/recordings/{recording_id}/speakers/{SLOT}/person", "admin", 200,
                     json={"person_id": person["person_id"], "speaker_id": speaker_id, "expected_person_id": None})
        start_cs, end_cs = _span_inside(start_ms)
        request = {
            "person_id": person["person_id"], "expected_person_revision": person["revision"],
            "recording_id": recording_id, "label": SLOT, "speaker_id": speaker_id, "segment_id": segment_id,
            "expected_segment_revision_version": 0, "start_cs": start_cs, "end_cs": end_cs,
        }
        preflight = session.call("POST", "/v1/admin/voice-reference-intents/preflight", "admin", 200, json=request)
        check(preflight["eligible"] is True, f"reference intent blocked: {preflight['blockers']}")
        granted = session.call("POST", "/v1/admin/voice-reference-intents", "admin", 201, json={
            **request, "preflight_token": preflight["preflight_token"],
            "confirm_single_speaker": True, "confirm_consent": True,
        })
        intents[key] = {"intent_id": granted["intent_id"], "start_cs": start_cs, "end_cs": end_cs}
    return person["person_id"], intents


def _pilot_config(root: Path, embedding_model: tuple[str, str] | None) -> dict[str, Any]:
    document: dict[str, Any] = {
        "format": PILOT_CONFIG_FORMAT,
        "enabled": True,
        "archive_data_dir": str(root / ARCHIVE_DIR),
        "store_id": "vrs_" + os.urandom(16).hex(),
        "store_dir": str(root / STORE_DIR),
        "witness_dir": str(root / WITNESS_DIR),
        "key_file": str(root / KEY_FILE),
        "key_id": KEY_ID,
    }
    if embedding_model is not None:  # recorded only; the intake never opens, hashes or fetches the model
        document["embedding_model"] = {"path": embedding_model[0], "sha256": embedding_model[1]}
    return document


def prepare(raw_root: str, *, embedding_model: tuple[str, str] | None = None, clock: Clock = utc_now,
            env: Mapping[str, str] | None = None, recordings: Mapping[str, bytes] | None = None) -> dict[str, Any]:
    """Creates the scratch root and prepares the synthetic archive, grants and pilot config. See the module doc.

    ``recordings`` (per key of RECORDING_SEEDS) are uploaded as given instead of generating them again; each must be
    byte-equal to ``synthetic_wav`` of its key, otherwise IntakeRefused is raised before anything is created.
    """
    uploads = _synthetic_recordings(recordings)
    root = create_scratch_root(raw_root, os.environ if env is None else env)
    manifest_path = root / MANIFEST_NAME
    manifest: dict[str, Any] = {
        "format": MANIFEST_FORMAT, "synthetic_only": True, "status": "preparing", "scratch_root": str(root),
        "intake_id": "vpi_" + os.urandom(16).hex(),
    }
    _write_private_json(manifest_path, manifest)
    for relative in PRIVATE_DIRS:
        os.mkdir(root / relative, 0o700)
        os.chmod(root / relative, 0o700)

    settings = intake_settings(root / ARCHIVE_DIR)
    init_db(settings.db_path)
    with _admin_session(settings, clock) as session:
        recording_ids = _ingest(session, settings, clock, uploads)
        person_id, intents = _grant_references(session, settings, recording_ids)
    _, _, query_start_ms, _ = _slot_and_segment(settings, recording_ids["query"])
    query_start_cs, query_end_cs = _span_inside(query_start_ms)

    config = _pilot_config(root, embedding_model)
    _write_private_json(root / CONFIG_FILE, config)
    manifest.update({
        "status": "prepared",
        "layout": {"archive_data_dir": ARCHIVE_DIR, "store_dir": STORE_DIR, "witness_dir": WITNESS_DIR,
                   "key_file": KEY_FILE, "pilot_config": CONFIG_FILE},
        "store_id": config["store_id"],
        "embedding_model_recorded": embedding_model is not None,
        "person_id": person_id,
        "references": {key: {"recording_id": recording_ids[key], "label": SLOT, **intents[key]}
                       for key in REFERENCE_KEYS},
        "query": {"recording_id": recording_ids["query"], "label": SLOT, "start_cs": query_start_cs,
                  "end_cs": query_end_cs, "linked": False, "intent": None},
    })
    _write_private_json(manifest_path, manifest)
    return {"ok": True, "code": "prepared", "manifest": MANIFEST_NAME,
            **{key: manifest[key] for key in ("intake_id", "layout", "store_id", "embedding_model_recorded",
                                              "person_id", "references", "query")}}


# --- command line ----------------------------------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthetic-only offline intake for the voice reference pilot.")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="create a NEW scratch root with a synthetic archive and grants")
    prep.add_argument("--scratch-root", required=True, help="absolute path that does not exist yet")
    prep.add_argument("--synthetic-only", action="store_true",
                      help="required: acknowledges that only generated WAVs are used and nothing is measured")
    prep.add_argument("--embedding-model-path", help="optional absolute path written into the pilot config only")
    prep.add_argument("--embedding-model-sha256", help="its recorded SHA-256 (64 lowercase hex digits)")
    return parser


def _embedding_model(args: argparse.Namespace) -> tuple[str, str] | None:
    path, sha256 = args.embedding_model_path, args.embedding_model_sha256
    if path is None and sha256 is None:
        return None
    if path is None or sha256 is None or not os.path.isabs(path) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise IntakeRefused("embedding_model_invalid", "give both --embedding-model-path (absolute) and "
                                                       "--embedding-model-sha256 (64 lowercase hex digits), or neither")
    return path, sha256


def main(argv: list[str] | None = None, *, clock: Clock = utc_now,
         env: Mapping[str, str] | None = None, emit: Callable[[str], None] = print) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if not args.synthetic_only:
            raise IntakeRefused("synthetic_only_required", "pass --synthetic-only: this intake accepts no real "
                                                           "audio and measures nothing")
        result = prepare(args.scratch_root, embedding_model=_embedding_model(args), clock=clock, env=env)
    except IntakeRefused as exc:
        print(f"voice-pilot-intake: {exc}", file=sys.stderr)
        emit(json.dumps({"ok": False, "code": exc.code}))
        return 2
    except SmokeFailure as exc:
        print(f"voice-pilot-intake: smoke check failed: {exc}", file=sys.stderr)
        emit(json.dumps({"ok": False, "code": "smoke_failed"}))
        return 1
    emit(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
