"""Offline, opt-in VAD recall benchmark: current energy VAD vs. Silero VAD (whisper.cpp).

Experiment only. Nothing here is imported by the production pipeline. It reads a manifest of
synthetic or manually labeled 16 kHz mono 16-bit WAV clips, runs the production energy VAD
(agentch.audio.detect_speech_regions with default VadSettings) and, for each candidate
(threshold, pad) pair, an explicitly provided local whisper.cpp `whisper-vad-speech-segments`
executable with an explicitly provided ggml Silero model. All intervals are mapped to one
source timeline in integer milliseconds, clipped to [0, clip duration], and scored against the
labels. Output is a single JSON object of numbers and manifest clip ids (no paths, no PCM).

It never downloads, installs or transmits anything and never calls a transcription provider.
Synthetic audio results are NOT evidence of real-world quality.

Manifest (JSON; all times in ms on the clip's own timeline, paths relative to the manifest):

    {"clips": [{"id": "c1", "wav": "c1.wav", "split": "dev",       # or "holdout"
                "speech":    [[500, 2100], ...],   # every labeled utterance (recall denominator)
                "quiet":     [[3000, 3600]],       # subset of speech that is soft/quiet
                "noise":     [[2200, 2900]],       # labeled non-speech noise
                "ambiguous": [[4000, 4300]]}]}     # unsure; never counted as noise or speech
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import selectors
import subprocess
import sys
import time
import wave
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from agentch.audio import PcmAudio, detect_speech_regions, frame_levels_dbfs
from agentch.config import VadSettings

Interval = tuple[int, int]

SAMPLE_RATE = 16_000
MAX_CLIP_SECONDS = 600
MAX_CLIPS = 500
MAX_TOOL_OUTPUT_BYTES = 1_000_000
MAX_SEGMENTS = 20_000
THRESHOLD_MIN, THRESHOLD_MAX = 0.05, 0.95
PAD_MAX_MS = 2_000
MERGE_GAP_MAX_MS = 10_000
DEFAULT_THRESHOLDS = (0.30, 0.40, 0.50)
DEFAULT_PADS_MS = (350, 500)
# Production energy VAD keeps silences shorter than this inside one region; using the same gap
# for Silero output makes retained-audio numbers comparable.
DEFAULT_MERGE_GAP_MS = VadSettings().min_silence_ms
# Tolerance for tool segments ending past the clip end (frame rounding); beyond this the time
# unit is probably wrong and the run is rejected rather than silently clipped.
END_OVERRUN_TOLERANCE_MS = 1_000
# An utterance counts as "covered" when at least this fraction of it is retained.
DEFAULT_COVERED_FRACTION = 0.9

_SEGMENT_RE = re.compile(
    r"speech segment\s+\d+\s*:\s*start\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*end\s*=\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_UNIT_TO_MS = {"cs": 10.0, "s": 1000.0, "ms": 1.0}


class EvalInputError(Exception):
    """Bad manifest, WAV or parameter. Fix the input; retrying will not help."""


class ToolUnavailableError(Exception):
    """The whisper.cpp executable or the model file is missing / not usable."""


class ToolRunError(Exception):
    """The VAD executable failed, timed out, or produced output outside the contract."""


# ---------------------------------------------------------------- interval math (integer ms)


def normalize(intervals: Iterable[Sequence[int]]) -> list[Interval]:
    """Sorted, overlap/touch-merged, empty intervals dropped."""
    cleaned = sorted((int(s), int(e)) for s, e in intervals if int(e) > int(s))
    out: list[Interval] = []
    for s, e in cleaned:
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def clip_to(intervals: Iterable[Sequence[int]], duration_ms: int) -> list[Interval]:
    return normalize((max(0, s), min(duration_ms, e)) for s, e in intervals)


def merge_gaps(intervals: Iterable[Sequence[int]], gap_ms: int) -> list[Interval]:
    """Merge neighbours separated by a gap strictly shorter than gap_ms (energy-VAD semantics)."""
    out: list[Interval] = []
    for s, e in normalize(intervals):
        if out and s - out[-1][1] < gap_ms:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def total_ms(intervals: Iterable[Sequence[int]]) -> int:
    return sum(e - s for s, e in normalize(intervals))


def overlap_ms(interval: Sequence[int], kept: Sequence[Interval]) -> int:
    s, e = interval
    return sum(max(0, min(e, ke) - max(s, ks)) for ks, ke in kept)


def intersection_ms(a: Iterable[Sequence[int]], b: Iterable[Sequence[int]]) -> int:
    kept = normalize(b)
    return sum(overlap_ms(iv, kept) for iv in normalize(a))


def subtract(a: Iterable[Sequence[int]], b: Iterable[Sequence[int]]) -> list[Interval]:
    out: list[Interval] = []
    cut = normalize(b)
    for s, e in normalize(a):
        cur = s
        for cs, ce in cut:
            if ce <= cur or cs >= e:
                continue
            if cs > cur:
                out.append((cur, cs))
            cur = max(cur, ce)
        if cur < e:
            out.append((cur, e))
    return out


# ---------------------------------------------------------------- inputs


@dataclass(frozen=True)
class Clip:
    clip_id: str
    wav: Path
    split: str
    speech: list[Interval]
    quiet: list[Interval]
    noise: list[Interval]
    ambiguous: list[Interval]


def read_wav(path: Path, max_seconds: int = MAX_CLIP_SECONDS) -> PcmAudio:
    """16 kHz mono 16-bit PCM only (no resampling: the tool and energy VAD must see identical audio)."""
    try:
        with wave.open(str(path), "rb") as handle:
            if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) != (1, 2, SAMPLE_RATE):
                raise EvalInputError("clip must be 16 kHz mono 16-bit PCM WAV")
            frames = handle.getnframes()
            if frames == 0:
                raise EvalInputError("clip WAV has no samples")
            if frames * 1000 // SAMPLE_RATE > max_seconds * 1000:
                raise EvalInputError(f"clip is longer than {max_seconds}s")
            data = handle.readframes(frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise EvalInputError("clip WAV cannot be read") from exc
    samples = np.frombuffer(data, dtype="<i2").astype(np.int16)
    return PcmAudio(samples=samples, sample_rate=SAMPLE_RATE)


def _intervals(raw: object, name: str, duration_ms: int) -> list[Interval]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise EvalInputError(f"'{name}' must be a list of [start_ms, end_ms]")
    out = []
    for item in raw:
        if (
            not isinstance(item, list) or len(item) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in item)
        ):
            raise EvalInputError(f"'{name}' entries must be [int start_ms, int end_ms]")
        s, e = item
        if not 0 <= s < e <= duration_ms:
            raise EvalInputError(f"'{name}' interval {item} is outside 0..{duration_ms} ms or empty")
        out.append((s, e))
    return out


def load_manifest(path: Path) -> tuple[list[Clip], dict[str, int]]:
    """Returns clips and their durations (ms). Labels are validated against the real WAV duration."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvalInputError("manifest cannot be read as JSON") from exc
    entries = doc.get("clips") if isinstance(doc, dict) else None
    if not isinstance(entries, list) or not entries or len(entries) > MAX_CLIPS:
        raise EvalInputError(f"manifest needs 1..{MAX_CLIPS} 'clips'")
    clips, durations, seen = [], {}, set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not isinstance(entry.get("wav"), str):
            raise EvalInputError("each clip needs string 'id' and 'wav'")
        cid = entry["id"]
        if cid in seen:
            raise EvalInputError(f"duplicate clip id {cid!r}")
        seen.add(cid)
        split = entry.get("split", "dev")
        if split not in ("dev", "holdout"):
            raise EvalInputError("'split' must be 'dev' or 'holdout'")
        wav = (path.parent / entry["wav"]).resolve()
        duration = read_wav(wav).duration_ms
        speech = _intervals(entry.get("speech"), "speech", duration)
        if not speech:
            raise EvalInputError(f"clip {cid!r} has no labeled speech")
        quiet = _intervals(entry.get("quiet"), "quiet", duration)
        if subtract(quiet, speech):
            raise EvalInputError(f"clip {cid!r}: every 'quiet' interval must lie inside 'speech'")
        noise = _intervals(entry.get("noise"), "noise", duration)
        ambiguous = _intervals(entry.get("ambiguous"), "ambiguous", duration)
        if intersection_ms(noise, speech) or intersection_ms(ambiguous, speech) or intersection_ms(noise, ambiguous):
            raise EvalInputError(f"clip {cid!r}: speech, noise and ambiguous must not overlap")
        # Utterances are kept as labeled (not merged) so each can be counted as missed.
        clips.append(Clip(cid, wav, split, sorted(speech), sorted(quiet), normalize(noise), normalize(ambiguous)))
        durations[cid] = duration
    return clips, durations


def validate_candidates(thresholds: Sequence[float], pads: Sequence[int], merge_gap_ms: int) -> None:
    if not thresholds or not pads:
        raise EvalInputError("need at least one threshold and one pad")
    for t in thresholds:
        if not (isinstance(t, (int, float)) and math.isfinite(t) and THRESHOLD_MIN <= t <= THRESHOLD_MAX):
            raise EvalInputError(f"threshold {t} outside [{THRESHOLD_MIN}, {THRESHOLD_MAX}]")
    for p in pads:
        if not (isinstance(p, int) and 0 <= p <= PAD_MAX_MS):
            raise EvalInputError(f"pad {p} outside 0..{PAD_MAX_MS} ms")
    if not 0 <= merge_gap_ms <= MERGE_GAP_MAX_MS:
        raise EvalInputError(f"merge gap outside 0..{MERGE_GAP_MAX_MS} ms")


# ---------------------------------------------------------------- near-silence-only comparator
#
# Conservative experimental comparator: keep ALL audio except long runs of near-digital silence.
# It is not a speech detector; it only answers "how much could we drop if we removed nothing but
# (near) digital silence?". In steady ambient sound it is expected to save little or nothing.

NEAR_SILENCE_DEFAULT_DBFS = -65.0
NEAR_SILENCE_DBFS_MIN, NEAR_SILENCE_DBFS_MAX = -90.0, -55.0
NEAR_SILENCE_MIN_RUN_MS = 1_000
NEAR_SILENCE_GUARD_MS = 450
NEAR_SILENCE_MIN_RUN_BOUNDS = (1_000, 60_000)
NEAR_SILENCE_GUARD_BOUNDS = (450, 5_000)


def validate_near_silence(threshold_dbfs: float, min_run_ms: int, guard_ms: int) -> None:
    if not (isinstance(threshold_dbfs, (int, float)) and math.isfinite(threshold_dbfs)
            and NEAR_SILENCE_DBFS_MIN <= threshold_dbfs <= NEAR_SILENCE_DBFS_MAX):
        raise EvalInputError(f"near-silence threshold outside [{NEAR_SILENCE_DBFS_MIN}, {NEAR_SILENCE_DBFS_MAX}] dBFS")
    lo, hi = NEAR_SILENCE_MIN_RUN_BOUNDS
    if not (isinstance(min_run_ms, int) and lo <= min_run_ms <= hi):
        raise EvalInputError(f"near-silence min run outside {lo}..{hi} ms")
    lo, hi = NEAR_SILENCE_GUARD_BOUNDS
    if not (isinstance(guard_ms, int) and lo <= guard_ms <= hi):
        raise EvalInputError(f"near-silence guard outside {lo}..{hi} ms")


def near_silence_kept(
    pcm: PcmAudio,
    threshold_dbfs: float = NEAR_SILENCE_DEFAULT_DBFS,
    min_run_ms: int = NEAR_SILENCE_MIN_RUN_MS,
    guard_ms: int = NEAR_SILENCE_GUARD_MS,
    frame_ms: int = VadSettings().frame_ms,
) -> list[Interval]:
    """Retained intervals (source ms): everything except near-silent runs >= min_run_ms, minus guards.

    Uses the same RMS frame levels as the energy VAD. Only complete frames may be judged silent; a
    trailing partial frame is zero-padded by frame_levels_dbfs (which would bias it quiet), so it is
    always kept and treated as ordinary signal. A guard of guard_ms is kept on every side of a
    silent run that borders signal; a run touching the clip start/end needs no guard on that side.
    """
    validate_near_silence(threshold_dbfs, min_run_ms, guard_ms)
    duration = pcm.duration_ms
    frame_len = SAMPLE_RATE * frame_ms // 1000
    if pcm.sample_rate != SAMPLE_RATE or frame_len * 1000 != SAMPLE_RATE * frame_ms:
        raise EvalInputError("near-silence comparator needs 16 kHz audio and whole-sample frames")
    full_frames = len(pcm.samples) // frame_len
    levels = frame_levels_dbfs(pcm, frame_ms)[:full_frames]
    silent = levels <= threshold_dbfs
    has_tail = len(pcm.samples) > full_frames * frame_len
    removed: list[Interval] = []
    i = 0
    while i < full_frames:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < full_frames and silent[j]:
            j += 1
        start, end = i * frame_ms, j * frame_ms
        if end - start >= min_run_ms:
            cut_s = start + (guard_ms if i > 0 else 0)
            cut_e = end - (guard_ms if (j < full_frames or has_tail) else 0)
            if cut_e > cut_s:
                removed.append((cut_s, cut_e))
        i = j
    return subtract([(0, duration)], removed)


# ---------------------------------------------------------------- whisper.cpp runner


def parse_segments(text: str, unit: str, duration_ms: int) -> list[Interval]:
    """Parse `Speech segment N: start = X, end = Y` lines; other lines are ignored."""
    scale = _UNIT_TO_MS[unit]
    out = []
    for match in _SEGMENT_RE.finditer(text):
        s, e = round(float(match.group(1)) * scale), round(float(match.group(2)) * scale)
        if e < s:
            raise ToolRunError("tool reported a segment with end < start")
        if e > duration_ms + END_OVERRUN_TOLERANCE_MS:
            raise ToolRunError("tool segment ends past the clip end; check --time-unit")
        out.append((s, e))
        if len(out) > MAX_SEGMENTS:
            raise ToolRunError("tool reported too many segments")
    return out


@dataclass(frozen=True)
class WhisperVadRunner:
    executable: Path
    model: Path
    threshold_flag: str = "-vt"
    pad_flag: str = "-vp"
    time_unit: str = "cs"
    timeout_seconds: float = 120.0
    extra_args: tuple[str, ...] = field(default_factory=tuple)

    def check(self) -> None:
        for label, p in (("executable", self.executable), ("model", self.model)):
            if not p.is_absolute():
                raise ToolUnavailableError(f"{label} path must be absolute")
            if not p.is_file():
                raise ToolUnavailableError(f"{label} not found")
        if not os.access(self.executable, os.X_OK):
            raise ToolUnavailableError("executable is not executable")
        if self.time_unit not in _UNIT_TO_MS:
            raise EvalInputError("time unit must be cs, s or ms")

    def command(self, wav: Path, threshold: float, pad_ms: int) -> list[str]:
        return [
            str(self.executable), "-vm", str(self.model), "-f", str(wav),
            self.threshold_flag, f"{threshold:.2f}", self.pad_flag, str(pad_ms), *self.extra_args,
        ]

    def __call__(self, wav: Path, threshold: float, pad_ms: int, duration_ms: int) -> list[Interval]:
        # stderr is discarded (may echo paths); stdout is read with a hard byte cap.
        try:
            proc = subprocess.Popen(
                self.command(wav, threshold, pad_ms),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise ToolUnavailableError("executable could not be started") from exc
        try:
            assert proc.stdout is not None
            deadline = time.monotonic() + self.timeout_seconds
            data = bytearray()
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise ToolRunError("tool timed out")
                    part = os.read(proc.stdout.fileno(), min(65536, MAX_TOOL_OUTPUT_BYTES + 1 - len(data)))
                    if not part:
                        break
                    data.extend(part)
                    if len(data) > MAX_TOOL_OUTPUT_BYTES:
                        raise ToolRunError("tool output exceeded the byte limit")
            code = proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as exc:
            raise ToolRunError("tool timed out") from exc
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()
        if code != 0:
            raise ToolRunError(f"tool exited with status {code}")
        return parse_segments(data.decode("utf-8", errors="replace"), self.time_unit, duration_ms)


Runner = Callable[[Path, float, int, int], list[Interval]]


# ---------------------------------------------------------------- scoring


def score_clip(clip: Clip, duration_ms: int, kept: Sequence[Interval], covered_fraction: float) -> dict:
    kept = normalize(kept)
    per_utt = [overlap_ms(u, kept) / (u[1] - u[0]) for u in clip.speech]
    per_quiet = [overlap_ms(q, kept) / (q[1] - q[0]) for q in clip.quiet]
    speech_union = normalize(clip.speech)
    unlabeled = subtract([(0, duration_ms)], speech_union + clip.noise + clip.ambiguous)
    return {
        "duration_ms": duration_ms,
        "speech_ms": total_ms(speech_union),
        "speech_retained_ms": intersection_ms(speech_union, kept),
        "utterances": len(clip.speech),
        "utterances_fully_missed": sum(1 for f in per_utt if f == 0),
        "utterances_under_covered": sum(1 for f in per_utt if f < covered_fraction),
        "quiet_intervals": len(clip.quiet),
        "quiet_fully_missed": sum(1 for f in per_quiet if f == 0),
        "quiet_under_covered": sum(1 for f in per_quiet if f < covered_fraction),
        "quiet_ms": total_ms(clip.quiet),
        "quiet_retained_ms": intersection_ms(clip.quiet, kept),
        "retained_ms": total_ms(kept),
        "noise_ms": total_ms(clip.noise),
        "noise_retained_ms": intersection_ms(clip.noise, kept),
        "ambiguous_ms": total_ms(clip.ambiguous),
        "ambiguous_retained_ms": intersection_ms(clip.ambiguous, kept),
        "unlabeled_ms": total_ms(unlabeled),
        "unlabeled_retained_ms": intersection_ms(unlabeled, kept),
    }


_SUM_KEYS = (
    "duration_ms", "speech_ms", "speech_retained_ms", "utterances", "utterances_fully_missed",
    "utterances_under_covered", "quiet_intervals", "quiet_fully_missed", "quiet_under_covered",
    "quiet_ms", "quiet_retained_ms", "retained_ms", "noise_ms", "noise_retained_ms",
    "ambiguous_ms", "ambiguous_retained_ms", "unlabeled_ms", "unlabeled_retained_ms",
)


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def with_ratios(m: dict) -> dict:
    return {
        **m,
        "speech_recall": _ratio(m["speech_retained_ms"], m["speech_ms"]),
        "quiet_recall": _ratio(m["quiet_retained_ms"], m["quiet_ms"]),
        "retained_fraction": _ratio(m["retained_ms"], m["duration_ms"]),
        "noise_retained_fraction": _ratio(m["noise_retained_ms"], m["noise_ms"]),
    }


def pool(rows: Iterable[dict]) -> dict:
    total = {k: 0 for k in _SUM_KEYS}
    for row in rows:
        for k in _SUM_KEYS:
            total[k] += row[k]
    return with_ratios(total)


def promotion_gate(holdout: dict | None, baseline_holdout: dict | None, min_recall: float) -> dict:
    """Recall-first gate on the separate holdout split. Advisory only; never changes runtime."""
    if holdout is None or not holdout["utterances"]:
        return {"passed": False, "reasons": ["no holdout clips"]}
    reasons = []
    if holdout["utterances_fully_missed"]:
        reasons.append("holdout has fully missed labeled utterances")
    if holdout["quiet_fully_missed"]:
        reasons.append("holdout has fully missed quiet intervals")
    if holdout["speech_recall"] is not None and holdout["speech_recall"] < min_recall:
        reasons.append(f"holdout speech recall below {min_recall}")
    if baseline_holdout and holdout["speech_recall"] is not None and baseline_holdout["speech_recall"] is not None:
        if holdout["speech_recall"] < baseline_holdout["speech_recall"]:
            reasons.append("holdout speech recall below the energy VAD baseline")
    return {"passed": not reasons, "reasons": reasons}


def evaluate(
    clips: Sequence[Clip],
    durations: dict[str, int],
    runner: Runner | None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    pads_ms: Sequence[int] = DEFAULT_PADS_MS,
    merge_gap_ms: int = DEFAULT_MERGE_GAP_MS,
    covered_fraction: float = DEFAULT_COVERED_FRACTION,
    min_holdout_recall: float = 0.98,
    energy_settings: VadSettings | None = None,
    near_silence_dbfs: float = NEAR_SILENCE_DEFAULT_DBFS,
    near_silence_min_run_ms: int = NEAR_SILENCE_MIN_RUN_MS,
    near_silence_guard_ms: int = NEAR_SILENCE_GUARD_MS,
) -> dict:
    validate_candidates(thresholds, pads_ms, merge_gap_ms)
    validate_near_silence(near_silence_dbfs, near_silence_min_run_ms, near_silence_guard_ms)
    if not 0 < covered_fraction <= 1 or not 0 < min_holdout_recall <= 1:
        raise EvalInputError("covered fraction and min holdout recall must be in (0, 1]")
    settings = energy_settings or VadSettings()

    def report(name: str, kept_by_clip: dict[str, list[Interval]]) -> dict:
        per_clip = {
            c.clip_id: score_clip(c, durations[c.clip_id], kept_by_clip[c.clip_id], covered_fraction) for c in clips
        }
        splits = {}
        for split in ("dev", "holdout"):
            rows = [per_clip[c.clip_id] for c in clips if c.split == split]
            splits[split] = pool(rows) if rows else None
        return {
            "method": name,
            "per_clip": {cid: with_ratios(m) for cid, m in per_clip.items()},
            "pooled": pool(per_clip.values()),
            "by_split": splits,
        }

    energy_kept, silence_kept = {}, {}
    for c in clips:
        pcm = read_wav(c.wav)
        regions = detect_speech_regions(pcm, settings).regions
        energy_kept[c.clip_id] = clip_to([(r.start_ms, r.end_ms) for r in regions], durations[c.clip_id])
        silence_kept[c.clip_id] = clip_to(
            near_silence_kept(pcm, near_silence_dbfs, near_silence_min_run_ms, near_silence_guard_ms, settings.frame_ms),
            durations[c.clip_id],
        )
    baseline = report("energy", energy_kept)
    near_silence = report("near_silence_only", silence_kept)
    near_silence.update(
        threshold_dbfs=near_silence_dbfs, min_run_ms=near_silence_min_run_ms, guard_ms=near_silence_guard_ms,
        note="removes only long near-silent runs; small savings in steady ambient sound are expected and "
             "high recall here is not evidence of speech quality",
    )
    near_silence["gate"] = promotion_gate(
        near_silence["by_split"]["holdout"], baseline["by_split"]["holdout"], min_holdout_recall
    )
    candidates = []
    if runner is not None:
        for t in thresholds:
            for p in pads_ms:
                kept = {
                    c.clip_id: merge_gaps(
                        clip_to(runner(c.wav, t, p, durations[c.clip_id]), durations[c.clip_id]), merge_gap_ms
                    )
                    for c in clips
                }
                r = report("silero_whisper_cpp", kept)
                r.update(threshold=t, pad_ms=p)
                r["gate"] = promotion_gate(r["by_split"]["holdout"], baseline["by_split"]["holdout"], min_holdout_recall)
                candidates.append(r)
    return {
        "schema": "agentch.vad_recall_eval.v1",
        "caveat": "synthetic or small hand-labeled clips; not evidence of real-world quality",
        "params": {
            "merge_gap_ms": merge_gap_ms,
            "covered_fraction": covered_fraction,
            "min_holdout_recall": min_holdout_recall,
            "clips": len(clips),
            "holdout_clips": sum(1 for c in clips if c.split == "holdout"),
        },
        "energy": baseline,
        "near_silence_only": near_silence,
        "candidates": candidates,
    }


# ---------------------------------------------------------------- CLI


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--vad-binary", type=Path, help="absolute path to whisper-vad-speech-segments")
    ap.add_argument("--vad-model", type=Path, help="absolute path to ggml Silero VAD model")
    ap.add_argument("--energy-only", action="store_true", help="skip the Silero tool (baseline only)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    ap.add_argument("--pads-ms", type=int, nargs="+", default=list(DEFAULT_PADS_MS))
    ap.add_argument("--merge-gap-ms", type=int, default=DEFAULT_MERGE_GAP_MS)
    ap.add_argument("--covered-fraction", type=float, default=DEFAULT_COVERED_FRACTION)
    ap.add_argument("--min-holdout-recall", type=float, default=0.98)
    ap.add_argument("--threshold-flag", default="-vt")
    ap.add_argument("--pad-flag", default="-vp")
    ap.add_argument("--time-unit", choices=sorted(_UNIT_TO_MS), default="cs",
                    help="unit of start/end printed by the tool (whisper.cpp prints centiseconds)")
    ap.add_argument("--timeout-seconds", type=float, default=120.0)
    ap.add_argument("--near-silence-dbfs", type=float, default=NEAR_SILENCE_DEFAULT_DBFS,
                    help=f"absolute frame RMS at/below which a frame is near-silent "
                         f"[{NEAR_SILENCE_DBFS_MIN}, {NEAR_SILENCE_DBFS_MAX}]")
    ap.add_argument("--near-silence-min-run-ms", type=int, default=NEAR_SILENCE_MIN_RUN_MS)
    ap.add_argument("--near-silence-guard-ms", type=int, default=NEAR_SILENCE_GUARD_MS)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        runner = None
        if not args.energy_only:
            if args.vad_binary is None or args.vad_model is None:
                raise ToolUnavailableError("--vad-binary and --vad-model are required (or pass --energy-only)")
            runner = WhisperVadRunner(
                args.vad_binary, args.vad_model, args.threshold_flag, args.pad_flag, args.time_unit,
                args.timeout_seconds,
            )
            runner.check()
        validate_candidates(args.thresholds, args.pads_ms, args.merge_gap_ms)
        clips, durations = load_manifest(args.manifest)
        result = evaluate(
            clips, durations, runner, args.thresholds, args.pads_ms, args.merge_gap_ms,
            args.covered_fraction, args.min_holdout_recall, None,
            args.near_silence_dbfs, args.near_silence_min_run_ms, args.near_silence_guard_ms,
        )
    except (EvalInputError, ToolUnavailableError, ToolRunError) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0
