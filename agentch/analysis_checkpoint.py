"""Durable boundary between streaming pass 1 (analysis) and pass 2 (chunk WAVs) (v0.2, Issue #18).

What is resumable, exactly: a *completed* pass 1. After pass 1 reached a verified EOF and the
chunk plan fit the budgets, the worker stores one small row per recording in
``streaming_analysis_checkpoints``: total sample count, sample rate, CRC-32 of the decoded PCM, the
VAD threshold and noise floor, and the speech regions as ``[[start_ms, end_ms], ...]``. A later
attempt (retry after a pass-2 failure, or a new claim after a crash during pass 2) that finds a
row matching the same original, decoder and analysis configuration skips pass 1 and runs pass 2
from the start of the recording. Nothing else is resumable:

* pass 1 itself is never resumed mid-way (an interrupted pass 1 leaves no row and is rerun);
* pass 2 always starts from sample 0 into a fresh generation directory: partial or unregistered
  chunk WAVs are never reused, and no seek into the compressed original is done;
* provider calls are unaffected (they start only after chunk registration, which clears the row).

Pass 2 still compares its own decode against the stored sample count and CRC-32, so a reused row
can never publish chunks of audio that differs from what VAD analysed; on such a mismatch the row
is deleted and the next attempt reruns pass 1. CRC-32 catches accidental decoder changes; it is not a
cryptographic check (the stored original is compared against the recorded SHA-256). No row is written for an
empty plan, and a loaded row with no regions is rejected, so a reuse always reaches that comparison.

The row holds no PCM, levels, text or path outside the stored original's relative path; it is at
most ``max_chunks_per_recording`` regions (checked before writing and again when read).
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from agentch.audio import SpeechRegion, VadResult, samples_to_ms
from agentch.config import VadSettings
from agentch.streaming_chunks import StreamAnalysis

# Bump when the stored row layout changes. Rows of another version are discarded, never migrated.
CHECKPOINT_FORMAT_VERSION = 1
# Bump whenever frame levels, the VAD or the PCM CRC definition change meaning. Part of the
# analysis fingerprint, so rows computed by an older algorithm are discarded and pass 1 reruns.
ANALYSIS_ALGORITHM_VERSION = "frame-rms-dbfs/1;vad-from-levels/1;crc32-s16le/1"
_HASH_BLOCK_BYTES = 1024 * 1024
_CRC_MAX = 0xFFFFFFFF


class CheckpointRejected(Exception):
    """A stored checkpoint is malformed or stale. `reason` is a fixed code, never data from the row."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class SourceIdentity:
    """The stored original a pass-1 result belongs to."""

    audio_file_id: int
    relative_path: str
    byte_size: int
    content_sha256: str


def analysis_fingerprint(vad: VadSettings, *, sample_rate: int, max_samples: int) -> str:
    """Hash of everything that decides pass-1 output: algorithm version, sample rate, cap, every VAD field.

    max_chunk_ms is a VAD field too (it only affects planning, which is recomputed on reuse, but
    including it keeps the rule simple: any VAD setting change discards the row). Chunk budgets are
    not included: plan_files enforces the current budgets again on every reuse.
    """
    payload = {
        "algorithm": ANALYSIS_ALGORITHM_VERSION,
        "sample_rate": sample_rate,
        "max_samples": max_samples,
        "vad": _vad_payload(vad),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


_PRESERVE_ONLY_FIELDS = ("mode", "near_silence_dbfs", "near_silence_min_run_ms", "near_silence_guard_ms")


def _vad_payload(vad: VadSettings) -> dict[str, object]:
    """Every VAD field. In the default energy mode the preserve-only fields are omitted, so default
    fingerprints stay identical to those written before AGENTCH_VAD_MODE existed (no needless pass-1
    rerun); switching modes either way always changes the fingerprint and discards the row."""
    payload = asdict(vad)
    if vad.mode == "energy":
        for name in _PRESERVE_ONLY_FIELDS:
            payload.pop(name, None)
    return payload


def file_sha256(path: Path) -> str:
    """SHA-256 of a stored original, read in fixed blocks (bounded memory, no decoding)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(_HASH_BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def current_source_identity(conn: sqlite3.Connection, recording_id: str) -> SourceIdentity | None:
    row = conn.execute(
        """SELECT a.id, a.relative_path, a.byte_size, r.content_sha256
           FROM audio_files AS a JOIN recordings AS r ON r.id = a.recording_id
           WHERE a.recording_id = ? AND a.kind = 'original' AND a.deleted_at_ms IS NULL
           ORDER BY a.id LIMIT 2""",
        (recording_id,),
    ).fetchall()
    if len(row) != 1:
        return None  # missing, or more than one live original: identity is ambiguous
    first = row[0]
    return SourceIdentity(first["id"], first["relative_path"], first["byte_size"], first["content_sha256"])


def encode_regions(regions: Sequence[SpeechRegion]) -> str:
    return json.dumps([[region.start_ms, region.end_ms] for region in regions], separators=(",", ":"))


def insert_checkpoint(
    conn: sqlite3.Connection,
    recording_id: str,
    *,
    lease_generation: int,
    identity: SourceIdentity,
    decoder_fingerprint: str,
    analysis_fp: str,
    analysis: StreamAnalysis,
    now_ms: int,
) -> None:
    """Replaces the recording's checkpoint. The caller must hold a lease-fenced transaction."""
    if not analysis.vad.regions:
        raise ValueError("no checkpoint for an analysis without speech regions")
    conn.execute("DELETE FROM streaming_analysis_checkpoints WHERE recording_id = ?", (recording_id,))
    conn.execute(
        """INSERT INTO streaming_analysis_checkpoints (
               recording_id, format_version, lease_generation, original_audio_file_id, original_relative_path,
               original_byte_size, original_sha256, decoder_fingerprint, analysis_fingerprint, sample_rate,
               total_samples, pcm_crc32, threshold_dbfs, noise_floor_dbfs, regions_json, created_at_ms)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            recording_id, CHECKPOINT_FORMAT_VERSION, lease_generation, identity.audio_file_id,
            identity.relative_path, identity.byte_size, identity.content_sha256, decoder_fingerprint, analysis_fp,
            analysis.sample_rate, analysis.total_samples, analysis.crc32, analysis.vad.threshold_dbfs,
            analysis.vad.noise_floor_dbfs, encode_regions(analysis.vad.regions), now_ms,
        ),
    )


def delete_checkpoint(conn: sqlite3.Connection, recording_id: str) -> None:
    conn.execute("DELETE FROM streaming_analysis_checkpoints WHERE recording_id = ?", (recording_id,))


def load_checkpoint_row(conn: sqlite3.Connection, recording_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM streaming_analysis_checkpoints WHERE recording_id = ?", (recording_id,)
    ).fetchone()


def validate_checkpoint(
    row: sqlite3.Row,
    *,
    identity: SourceIdentity,
    decoder_fingerprint: str,
    analysis_fp: str,
    lease_generation: int,
    sample_rate: int,
    max_samples: int,
    max_regions: int,
    vad: VadSettings,
) -> StreamAnalysis:
    """Rebuilds the pass-1 result from a stored row, or raises CheckpointRejected.

    Checks, in order: format version, writer generation (strictly older than this claim),
    original identity (file row id, path, byte size, content hash), decoder and analysis
    fingerprints, then every value's type and range, and the regions' shape. It does not touch
    the file system; the caller verifies the on-disk original separately.
    """
    if _int(row["format_version"]) != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointRejected("format_version")
    generation = _int(row["lease_generation"])
    if generation is None or not 0 <= generation < lease_generation:
        raise CheckpointRejected("lease_generation")
    if (
        _int(row["original_audio_file_id"]) != identity.audio_file_id
        or row["original_relative_path"] != identity.relative_path
        or _int(row["original_byte_size"]) != identity.byte_size
        or row["original_sha256"] != identity.content_sha256
    ):
        raise CheckpointRejected("original_identity")
    if row["decoder_fingerprint"] != decoder_fingerprint:
        raise CheckpointRejected("decoder_fingerprint")
    if row["analysis_fingerprint"] != analysis_fp:
        raise CheckpointRejected("analysis_fingerprint")
    if _int(row["sample_rate"]) != sample_rate:
        raise CheckpointRejected("sample_rate")
    total_samples = _int(row["total_samples"])
    if total_samples is None or not 0 < total_samples <= max_samples:
        raise CheckpointRejected("total_samples")
    crc = _int(row["pcm_crc32"])
    if crc is None or not 0 <= crc <= _CRC_MAX:
        raise CheckpointRejected("pcm_crc32")
    threshold, noise_floor = row["threshold_dbfs"], row["noise_floor_dbfs"]
    if not (_finite(threshold) and _finite(noise_floor)):
        raise CheckpointRejected("levels")
    if vad.mode == "preserve":
        if threshold != vad.near_silence_dbfs:
            raise CheckpointRejected("levels")
    elif not vad.threshold_floor_dbfs <= threshold <= vad.threshold_ceiling_dbfs:
        raise CheckpointRejected("levels")
    duration_ms = samples_to_ms(total_samples, sample_rate)
    regions = _decode_regions(row["regions_json"], duration_ms, max_regions)
    return StreamAnalysis(
        total_samples=total_samples,
        sample_rate=sample_rate,
        crc32=crc,
        vad=VadResult(regions, float(threshold), float(noise_floor)),
    )


def _decode_regions(raw: object, duration_ms: int, max_regions: int) -> tuple[SpeechRegion, ...]:
    if not isinstance(raw, str) or len(raw) > 64 * (max_regions + 1):
        raise CheckpointRejected("regions")
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError, TypeError):  # incl. JSONDecodeError, deep nesting
        raise CheckpointRejected("regions") from None
    # An empty list is never stored (no checkpoint for a plan without provider work), so a loaded
    # empty list is malformed: reusing it would skip the pass-2 decode verification.
    if not isinstance(parsed, list) or not parsed or len(parsed) > max_regions:
        raise CheckpointRejected("regions")
    regions: list[SpeechRegion] = []
    previous_end = -1
    for item in parsed:
        if not (isinstance(item, list) and len(item) == 2 and all(_int(value) is not None for value in item)):
            raise CheckpointRejected("regions")
        start, end = item
        # The detector merges regions closer than 1 ms, so stored regions are strictly separated.
        if not (0 <= start < end <= duration_ms and start > previous_end):
            raise CheckpointRejected("regions")
        regions.append(SpeechRegion(start, end))
        previous_end = end
    return tuple(regions)


def _int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _finite(value: object) -> bool:
    return isinstance(value, float) and math.isfinite(value)
