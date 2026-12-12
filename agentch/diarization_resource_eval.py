"""Opt-in resource measurement of long-timeline diarization with the pinned real model (offline).

Purpose: measure what running the pinned sherpa-onnx diarizer over a long recording costs on
Linux (wall time, peak RSS, real model calls) when the recording is cut into bounded
overlapping PCM windows, before any long-recording path is wired into the worker. It reuses
the existing building blocks unchanged:

    generated PcmBlock stream -> agentch.pcm_windows -> diarization_window_eval.diarize_window
                              -> native engine loaded by agentch.diarizer_sherpa

Scope and non-goals:

* Generated material only. The timeline is a deterministic harmonic-tone pattern with three
  pseudo-voices, short pauses and long digital silences. No recorded or downloaded voice, no
  user file, no transcript, no API key, no network. Nothing is written to disk.
* Two fixed profiles, never arbitrary lengths: ``control-5min`` (300 s, speech pattern only)
  and ``timeline-60min`` (3600 s, 30 % digital silence). Together they walk 65 minutes of
  source timeline, but only the windows that contain non-zero samples reach the model.
* Windows that are entirely digital silence are skipped *before* the model and counted as
  such; they involve no inference and their time is never reported as inference. Every other
  window is one real ``engine.process`` call, counted by a wrapper. The expected split is
  computed from the generator alone (``planned_silent_windows``) and the summary fails if the
  counted calls disagree with it or with the per-window rows.
* Bounded: a cooperative wall-clock budget is checked before each window, an RSS cap is
  checked after each window, and the parent kills the child at a hard timeout (plus a CPU
  rlimit backstop). Hitting any of them yields an ``abstained`` record that states how much
  of the timeline was covered; partial numbers are never reported as a measured profile.
* No accuracy claim and no extrapolation. Turn counts are reported only as plumbing evidence;
  nothing here estimates speaker-separation quality or the cost of timelines longer than the
  one actually processed.
* Not used by the worker, API, MCP server or schema. No default, flag or limit changes.

Output: one JSON object (bounded size, no paths, PCM, cluster numbers or labels).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import secrets
import statistics
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from agentch.diarization import DiarizationError
from agentch.diarization_window_eval import EvalInputError, diarize_window, run_isolated
from agentch.pcm_windows import (
    DEFAULT_OVERLAP_SAMPLES,
    DEFAULT_WINDOW_SAMPLES,
    SAMPLE_RATE,
    PcmWindowConfig,
    iter_pcm_windows,
    window_count,
)
from agentch.streaming_pcm import PcmBlock

SCHEMA = "agentch.diarization_resource_eval/v1"
BLOCK_SAMPLES = SAMPLE_RATE  # 1 s generated blocks; only one block exists at a time


@dataclass(frozen=True)
class Profile:
    name: str
    total_seconds: int
    max_wall_budget_seconds: int  # ceiling for --wall-budget-seconds (model load + inference)
    description: str

    @property
    def total_samples(self) -> int:
        return self.total_seconds * SAMPLE_RATE


PROFILES = {
    p.name: p
    for p in (
        Profile("control-5min", 300, 900, "first 300 s of the pattern: speech-like tones in every window"),
        Profile("timeline-60min", 3600, 3000, "six 600 s cycles: 420 s speech-like tones, 180 s digital silence"),
    )
}
# Extra time the parent allows on top of the cooperative budget before killing the child
# (one slow window can overrun the budget check, which only runs between windows).
HARD_TIMEOUT_MARGIN_SECONDS = 300
CPU_BACKSTOP_MARGIN_SECONDS = 30
# Abstain once the child's resident set exceeds this. The default stays below the 4 GiB
# worker mem_limit in docker-compose.yml, so the cap trips before the kernel OOM killer.
DEFAULT_RSS_ABSTAIN_MIB = 3584
MIN_RSS_ABSTAIN_MIB, MAX_RSS_ABSTAIN_MIB = 256, 8192

# --- generated timeline ----------------------------------------------------------------------

SPEECH_CYCLE_SECONDS = 600
SPEECH_SECONDS_PER_CYCLE = 420  # followed by 180 s of exact zeros
# One 26 s turn pattern, repeated through each speech part. None is an exact-zero pause.
TURN_PATTERN = (("A", 7.0), (None, 0.8), ("B", 5.5), (None, 1.2), ("A", 3.0), (None, 0.5), ("C", 6.0), (None, 2.0))
# Pseudo-voice: fundamental (Hz) and harmonic roll-off exponent. Tones, not human voices.
VOICES = {"A": (118.0, 1.0), "B": (205.0, 1.3), "C": (160.0, 0.8)}
VOICE_CODES = {name: code for code, name in enumerate(sorted(VOICES), start=1)}
HARMONICS = 12
TONE_PEAK = 0.3 * 32767
NOISE_AMPLITUDE = 12.0  # faint deterministic noise, only inside voiced turns
_NOISE_MULTIPLIER = np.uint64(0x9E3779B97F4A7C15)  # Fibonacci hashing constant

_PATTERN_CODES = np.array([VOICE_CODES[v] if v else 0 for v, _ in TURN_PATTERN], dtype=np.int8)
_PATTERN_ENDS = np.cumsum([round(seconds * SAMPLE_RATE) for _, seconds in TURN_PATTERN])
PATTERN_SAMPLES = int(_PATTERN_ENDS[-1])


def voice_activity(start_sample: int, count: int) -> np.ndarray:
    """Voice code per sample (0 = exact silence) for the absolute range [start, start + count)."""
    n = np.arange(start_sample, start_sample + count, dtype=np.int64)
    cycle_pos = n % (SPEECH_CYCLE_SECONDS * SAMPLE_RATE)
    codes = _PATTERN_CODES[np.searchsorted(_PATTERN_ENDS, cycle_pos % PATTERN_SAMPLES, side="right")]
    return np.where(cycle_pos < SPEECH_SECONDS_PER_CYCLE * SAMPLE_RATE, codes, 0).astype(np.int8)


def sample_noise(n: np.ndarray) -> np.ndarray:
    """Uniform noise in [-NOISE_AMPLITUDE, NOISE_AMPLITUDE) hashed from absolute sample indices,
    so the signal does not depend on where block edges fall (uint64 wrap-around is intended)."""
    top_bits = (n.astype(np.uint64) * _NOISE_MULTIPLIER) >> np.uint64(40)  # top 24 of 64 bits
    return (top_bits.astype(np.float64) / float(1 << 24) * 2.0 - 1.0) * NOISE_AMPLITUDE


def render_block(start_sample: int, count: int) -> tuple[np.ndarray, int]:
    """int16 PCM for one block plus its voiced-sample count. Stateless: depends only on offsets."""
    codes = voice_activity(start_sample, count)
    out = np.zeros(count, dtype=np.float64)
    n = np.arange(start_sample, start_sample + count, dtype=np.int64)
    t = n / SAMPLE_RATE
    for name, (f0, rolloff) in VOICES.items():
        mask = codes == VOICE_CODES[name]
        if not mask.any():
            continue
        tm = t[mask]
        # Closed-form phase of f0 * (1 + 0.02 sin(2*pi*5t)): continuous across block edges.
        phase = 2 * np.pi * f0 * (tm - 0.02 * np.cos(2 * np.pi * 5.0 * tm) / (2 * np.pi * 5.0))
        weights = np.arange(1, HARMONICS + 1, dtype=np.float64) ** -rolloff
        tone = np.sin(np.outer(phase, np.arange(1, HARMONICS + 1))) @ weights / weights.sum()
        envelope = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * tm - np.pi / 2) ** 2
        out[mask] = TONE_PEAK * envelope * tone
    voiced = codes != 0
    out[voiced] += sample_noise(n[voiced])
    return np.clip(np.round(out), -32768, 32767).astype(np.int16), int(voiced.sum())


class SyntheticTimeline:
    """Yields contiguous 1 s PcmBlocks of the generated pattern and counts what it produced."""

    def __init__(self, total_samples: int, block_samples: int = BLOCK_SAMPLES) -> None:
        if not 0 < total_samples <= max(p.total_samples for p in PROFILES.values()):
            raise EvalInputError("timeline length is outside the profile range")
        self.total_samples = total_samples
        self.block_samples = block_samples
        self.generated_samples = 0
        self.voiced_samples = 0

    def blocks(self) -> Iterator[PcmBlock]:
        start = 0
        while start < self.total_samples:
            count = min(self.block_samples, self.total_samples - start)
            samples, voiced = render_block(start, count)
            self.generated_samples += count
            self.voiced_samples += voiced
            yield PcmBlock(start_sample=start, samples=samples)
            start += count


# --- Linux resource readings -----------------------------------------------------------------


def read_proc_status_kib(field: str) -> int | None:
    """VmRSS / VmHWM of this process in KiB (Linux only; None elsewhere)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def ru_maxrss_kib(who: int = resource.RUSAGE_SELF) -> int:
    value = resource.getrusage(who).ru_maxrss
    return value // 1024 if sys.platform == "darwin" else value  # macOS reports bytes, Linux KiB


def _rlimit(name: str) -> list[int | str] | None:
    which = getattr(resource, name, None)
    if which is None:
        return None
    try:
        soft, hard = resource.getrlimit(which)
    except (ValueError, OSError):
        return None
    return ["unlimited" if v == resource.RLIM_INFINITY else v for v in (soft, hard)]


def _cgroup_value(name: str) -> str | None:
    try:
        return Path("/sys/fs/cgroup", name).read_text()[:64].strip()
    except OSError:
        return None


def limits_snapshot() -> dict[str, Any]:
    """Process and cgroup limits as seen from inside this process (absent values are null)."""
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    return {
        "platform": f"{platform.system()}-{platform.machine()}",
        "cpu_count": os.cpu_count(),
        "cpu_affinity": affinity,
        "rlimits": {n: _rlimit(n) for n in ("RLIMIT_AS", "RLIMIT_DATA", "RLIMIT_CPU", "RLIMIT_NPROC")},
        # cgroup v2 files; memory.peak is container-wide and cumulative since container start.
        "cgroup": {n: _cgroup_value(n) for n in ("memory.max", "memory.swap.max", "memory.peak", "cpu.max", "pids.max")},
        "thread_env": {n: os.environ.get(n) for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }


# --- child: one profile in one fresh process -------------------------------------------------


class CountingEngine:
    """Forwards to the real engine and counts actual ``process`` calls."""

    def __init__(self, real: Any) -> None:
        self._real = real
        self.calls = 0

    def process(self, audio: np.ndarray) -> Any:
        self.calls += 1
        return self._real.process(audio)


@dataclass(frozen=True)
class Caps:
    wall_budget_seconds: int
    rss_abstain_kib: int
    hard_timeout_seconds: int  # enforced by the parent; recorded here for completeness


def window_config(total_samples: int) -> PcmWindowConfig:
    """The pcm_windows defaults (60 s windows, 4 s overlap) sized exactly for one profile."""
    return PcmWindowConfig(
        window_samples=DEFAULT_WINDOW_SAMPLES,
        overlap_samples=DEFAULT_OVERLAP_SAMPLES,
        max_source_samples=total_samples,
        max_block_samples=BLOCK_SAMPLES,
        max_windows=window_count(total_samples, DEFAULT_WINDOW_SAMPLES, DEFAULT_OVERLAP_SAMPLES),
    )


def planned_silent_windows(total_samples: int, cfg: PcmWindowConfig) -> int:
    """Windows whose generated samples are all exact zeros, derived from ``voice_activity`` only.

    Independent of the measurement loop (which inspects the PCM it received), so the two can be
    cross-checked: a mismatch means the windowing or the skip rule did not do what is reported.
    Window k covers [k * stride, min(k * stride + window, total)); the tail is never padded.
    """
    windows = window_count(total_samples, cfg.window_samples, cfg.overlap_samples)
    silent = 0
    for k in range(windows):
        start = k * cfg.stride_samples
        end = min(start + cfg.window_samples, total_samples)
        if not voice_activity(start, end - start).any():
            silent += 1
    return silent


def measure_profile(
    profile: Profile,
    engine_factory: Callable[[], Any],
    caps: Caps,
    *,
    config: PcmWindowConfig | None = None,
    clock: Callable[[], float] = time.monotonic,
    rss_reader: Callable[[], int | None] = lambda: read_proc_status_kib("VmRSS"),
) -> dict[str, Any]:
    """Loads the engine, walks the generated timeline window by window and returns the record.

    Raises on engine/windowing errors (the caller reports a failure, never a partial record).
    """
    cfg = config if config is not None else window_config(profile.total_samples)
    planned = window_count(profile.total_samples, cfg.window_samples, cfg.overlap_samples)
    planned_silent = planned_silent_windows(profile.total_samples, cfg)
    timeline = SyntheticTimeline(profile.total_samples)
    rss_before_load = rss_reader()
    started = clock()
    engine = CountingEngine(engine_factory())
    load_seconds = clock() - started
    rss_after_load = rss_reader()
    scope = "resource-" + secrets.token_hex(16)  # one recording, never printed
    per_window: list[list[Any]] = []
    call_seconds: list[float] = []
    silent_skipped = turns_total = covered = 0
    abstention: dict[str, Any] | None = None
    windows = iter_pcm_windows(timeline.blocks(), cfg)
    try:
        for window in windows:
            elapsed = clock() - started
            if elapsed > caps.wall_budget_seconds:
                abstention = {"reason": "wall_budget_exceeded", "before_window": window.index,
                              "elapsed_seconds": round(elapsed, 3)}
                break
            if not window.samples.any():
                silent_skipped += 1
                per_window.append([window.index, window.start_sample, window.end_sample, "silent_skipped",
                                   None, None, rss_reader()])
            else:
                call_start = clock()
                result = diarize_window(engine, window, scope)
                seconds = clock() - call_start
                call_seconds.append(seconds)
                turns_total += len(result.turns)
                per_window.append([window.index, window.start_sample, window.end_sample, "model",
                                   round(seconds, 3), len(result.turns), rss_reader()])
            covered = window.end_sample
            rss = per_window[-1][-1]
            if rss is not None and rss > caps.rss_abstain_kib:
                abstention = {"reason": "rss_cap_exceeded", "after_window": window.index, "vmrss_kib": rss}
                break
    finally:
        windows.close()
    total_seconds = clock() - started
    usage = resource.getrusage(resource.RUSAGE_SELF)
    inference_seconds = sum(call_seconds)
    model_audio_samples = sum(w[2] - w[1] for w in per_window if w[3] == "model")
    silent_audio_samples = sum(w[2] - w[1] for w in per_window if w[3] == "silent_skipped")
    return {
        "schema": SCHEMA,
        "profile": profile.name,
        "outcome": "abstained" if abstention else "measured",
        "abstention": abstention,
        "synthetic_input": True,
        "accuracy_claim": "none",
        "extrapolation": "none",
        "source_timeline": {
            "description": profile.description,
            "sample_rate": SAMPLE_RATE,
            "total_samples": profile.total_samples,
            "total_seconds": profile.total_seconds,
            "generated_samples": timeline.generated_samples,
            "voiced_samples_generated": timeline.voiced_samples,
            "covered_samples": covered,
        },
        "windows": {
            "window_samples": cfg.window_samples,
            "overlap_samples": cfg.overlap_samples,
            "planned": planned,
            # Expected split from the generator alone; summarize() cross-checks the counts below.
            "planned_silent": planned_silent,
            "planned_model_calls": planned - planned_silent,
            "attempted": len(per_window),
            # Skipped before the model: no inference happened for these windows.
            "silent_skipped": silent_skipped,
            "silent_skipped_samples": silent_audio_samples,
            "non_silent_attempted": len(call_seconds),
            # Audio actually handed to the model (overlap counted twice).
            "model_input_samples": model_audio_samples,
            "per_window_columns": ["index", "start_sample", "end_sample", "kind", "call_seconds", "turns", "vmrss_kib"],
            "per_window": per_window,
        },
        "model_calls": engine.calls,
        "turns_total": turns_total,  # plumbing evidence only, not a quality measure
        "engine_type": f"{type(engine._real).__module__}.{type(engine._real).__name__}",  # noqa: SLF001
        "wall_seconds": {
            "model_load": round(load_seconds, 3),
            "inference": round(inference_seconds, 3),
            "total": round(total_seconds, 3),
            "per_call_min": round(min(call_seconds), 3) if call_seconds else None,
            "per_call_median": round(statistics.median(call_seconds), 3) if call_seconds else None,
            "per_call_max": round(max(call_seconds), 3) if call_seconds else None,
            # Measured inference time / audio sent to the model (overlap counted twice).
            "inference_per_model_audio_second": round(inference_seconds / (model_audio_samples / SAMPLE_RATE), 4)
            if model_audio_samples else None,
        },
        "cpu_seconds": round(usage.ru_utime + usage.ru_stime, 3),
        "rss_kib": {
            "before_model_load": rss_before_load,
            "after_model_load": rss_after_load,
            "peak_vmhwm": read_proc_status_kib("VmHWM"),
            "peak_ru_maxrss": ru_maxrss_kib(),
            "last_vmrss": per_window[-1][-1] if per_window else rss_after_load,
        },
        "caps": {
            "wall_budget_seconds": caps.wall_budget_seconds,
            "rss_abstain_kib": caps.rss_abstain_kib,
            "hard_timeout_seconds": caps.hard_timeout_seconds,
            "max_windows": cfg.max_windows,
        },
        "limits": limits_snapshot(),
    }


def build_real_engine(segmentation_model: Path, embedding_model: Path) -> Any:
    """The pinned native engine via the unchanged short-recording factory (CPU, one thread)."""
    from agentch.diarizer_sherpa import SherpaOnnxOptions, build_sherpa_onnx_diarizer

    options = SherpaOnnxOptions(
        segmentation_model=segmentation_model,
        embedding_model=embedding_model,
        cluster_threshold=0.5,
        max_audio_seconds=DEFAULT_WINDOW_SAMPLES // SAMPLE_RATE,
    )
    return build_sherpa_onnx_diarizer(options)._engine  # noqa: SLF001 - reuse the validated native engine


def build_child_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="diarization_resource_eval-child", allow_abbrev=False)
    parser.add_argument("--profile", required=True, choices=sorted(PROFILES))
    parser.add_argument("--segmentation-model", required=True, type=Path)
    parser.add_argument("--embedding-model", required=True, type=Path)
    parser.add_argument("--wall-budget-seconds", required=True, type=int)
    parser.add_argument("--rss-abstain-mib", required=True, type=int)
    parser.add_argument("--hard-timeout-seconds", required=True, type=int)
    return parser


def child_main(argv: list[str] | None = None) -> int:
    """Internal subprocess entry: prints one record; errors carry the type only (no paths)."""
    args = build_child_parser().parse_args(argv)
    try:
        soft = args.hard_timeout_seconds + CPU_BACKSTOP_MARGIN_SECONDS
        resource.setrlimit(resource.RLIMIT_CPU, (soft, soft + 10))  # SIGXCPU first, SIGKILL 10 s later
    except (ValueError, OSError):
        pass  # recorded through limits_snapshot either way
    caps = Caps(args.wall_budget_seconds, args.rss_abstain_mib * 1024, args.hard_timeout_seconds)
    try:
        record = measure_profile(
            PROFILES[args.profile], lambda: build_real_engine(args.segmentation_model, args.embedding_model), caps
        )
    except (EvalInputError, DiarizationError) as exc:
        record = {"result": "fail", "reason": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:  # noqa: BLE001 - binding text may echo model paths
        record = {"result": "fail", "reason": type(exc).__name__}
    else:
        record["result"] = "ok"
    print(json.dumps(record, sort_keys=True), flush=True)
    return 0 if record["result"] == "ok" else 1


# --- parent: environment checks, one child per profile, final summary ------------------------

# run_isolated reasons that mean a cap stopped the child (an abstention, not a defect).
_CAP_REASONS = (("timeout after", "hard_timeout"), ("child exceeded its CPU-time backstop", "cpu_backstop"),
                ("child terminated by signal 9", "killed_sigkill_possibly_memory_limit"))


def network_interfaces() -> list[str] | None:
    try:
        lines = Path("/proc/net/dev").read_text().splitlines()[2:]
    except OSError:
        return None
    return sorted(line.split(":", 1)[0].strip() for line in lines if ":" in line)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_profile_isolated(profile: Profile, child_argv: list[str], hard_timeout: int,
                         command: list[str] | None = None) -> dict[str, Any]:
    """Runs one profile in a fresh child; maps cap kills to abstentions with parent-side evidence."""
    cmd = command if command is not None else [
        sys.executable, "-I", "-c",
        "from agentch.diarization_resource_eval import child_main; raise SystemExit(child_main())",
    ]
    started = time.monotonic()
    result = run_isolated(child_argv, hard_timeout, command=cmd)
    parent_seen = {
        "wall_seconds": round(time.monotonic() - started, 3),
        # Max over every child this parent has waited for so far (earlier profiles included).
        "children_ru_maxrss_kib_cumulative": ru_maxrss_kib(resource.RUSAGE_CHILDREN),
        "cgroup_memory_peak": _cgroup_value("memory.peak"),
    }
    if result.get("result") == "ok":
        result.pop("result")
        result["parent_observed"] = parent_seen
        return result
    reason = str(result.get("reason", "unknown"))
    for prefix, code in _CAP_REASONS:
        if reason.startswith(prefix):
            return {"schema": SCHEMA, "profile": profile.name, "outcome": "abstained",
                    "abstention": {"reason": code, "detail": reason}, "synthetic_input": True,
                    "accuracy_claim": "none", "extrapolation": "none", "parent_observed": parent_seen}
    return {"schema": SCHEMA, "profile": profile.name, "outcome": "fail", "reason": reason,
            "parent_observed": parent_seen}


def _bounded_int(name: str, low: int, high: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{name} must be an integer") from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{name} must be in {low}..{high}")
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diarization_resource_eval", allow_abbrev=False,
        description="Opt-in resource measurement of the pinned diarizer over generated long timelines "
        "(offline, CPU only, no accuracy claim). Prints one bounded JSON object.",
    )
    parser.add_argument("--profile", action="append", choices=sorted(PROFILES), required=True,
                        help="repeat to run several profiles, each in its own fresh child process")
    parser.add_argument("--segmentation-model", required=True, type=Path, help="absolute path to the pyannote .onnx")
    parser.add_argument("--embedding-model", required=True, type=Path, help="absolute path to the embedding .onnx")
    parser.add_argument("--segmentation-sha256", default=None, type=_sha256_hex,
                        help="expected digest (64 hex); checked before any child starts")
    parser.add_argument("--embedding-sha256", default=None, type=_sha256_hex,
                        help="expected digest (64 hex); checked before any child starts")
    parser.add_argument("--wall-budget-seconds", type=_bounded_int("--wall-budget-seconds", 30, 3000),
                        help="per-profile cooperative budget; defaults to and may not exceed the profile ceiling")
    parser.add_argument("--rss-abstain-mib", default=DEFAULT_RSS_ABSTAIN_MIB,
                        type=_bounded_int("--rss-abstain-mib", MIN_RSS_ABSTAIN_MIB, MAX_RSS_ABSTAIN_MIB))
    parser.add_argument("--require-no-network", action="store_true", help="fail unless only loopback exists")
    parser.add_argument("--require-real-engine", action="store_true",
                        help="fail unless both digests are pinned and every measured record used a "
                        "sherpa_onnx engine object")
    return parser


def _sha256_hex(text: str) -> str:
    """A full lowercase SHA-256 hex digest; prefixes or other lengths are rejected, not matched."""
    value = text.strip().lower()
    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise argparse.ArgumentTypeError("digest must be 64 hexadecimal characters")
    return value


def _fail(reason: str) -> dict[str, Any]:
    return {"schema": SCHEMA, "result": "fail", "reason": reason}


def run(args: argparse.Namespace) -> dict[str, Any]:
    interfaces = network_interfaces()
    if args.require_no_network and interfaces != ["lo"]:
        return _fail(f"expected only loopback, found {interfaces}")
    if args.require_real_engine and not (args.segmentation_sha256 and args.embedding_sha256):
        return _fail("--require-real-engine needs both --segmentation-sha256 and --embedding-sha256")
    for label, path, expected in (("segmentation", args.segmentation_model, args.segmentation_sha256),
                                  ("embedding", args.embedding_model, args.embedding_sha256)):
        if not path.is_absolute() or not path.is_file():
            return _fail(f"{label} model is not an absolute path to a regular file")
        if expected and sha256_file(path) != expected:
            return _fail(f"{label} model digest mismatch")
    records = []
    for name in dict.fromkeys(args.profile):  # keep order, drop repeats
        profile = PROFILES[name]
        budget = min(args.wall_budget_seconds or profile.max_wall_budget_seconds, profile.max_wall_budget_seconds)
        hard_timeout = budget + HARD_TIMEOUT_MARGIN_SECONDS
        child_argv = [
            "--profile", name, "--segmentation-model", str(args.segmentation_model),
            "--embedding-model", str(args.embedding_model), "--wall-budget-seconds", str(budget),
            "--rss-abstain-mib", str(args.rss_abstain_mib), "--hard-timeout-seconds", str(hard_timeout),
        ]
        records.append(run_profile_isolated(profile, child_argv, hard_timeout))
    return summarize(records, interfaces, require_real_engine=args.require_real_engine)


def call_accounting_problems(record: dict[str, Any]) -> list[str]:
    """Disagreements between the counted model calls, the per-window rows and the generator plan.

    Only a measured (complete) record is checked against the plan; the row checks hold for any
    record that has rows. An empty list means every reported model call is a counted
    ``engine.process`` call and every skipped window was planned to be silent.
    """
    w = record["windows"]
    kinds = [row[3] for row in w["per_window"]]
    problems = []
    if not record["model_calls"] == w["non_silent_attempted"] == kinds.count("model"):
        problems.append("counted model calls disagree with the per-window rows")
    if w["silent_skipped"] != kinds.count("silent_skipped") or len(kinds) != w["attempted"]:
        problems.append("silent-skip count disagrees with the per-window rows")
    if record.get("outcome") == "measured" and (
        w["attempted"] != w["planned"]
        or w["silent_skipped"] != w["planned_silent"]
        or record["model_calls"] != w["planned_model_calls"]
    ):
        problems.append("window split differs from the generator plan")
    return problems


def summarize(records: list[dict[str, Any]], interfaces: list[str] | None, *, require_real_engine: bool) -> dict[str, Any]:
    """Overall result: pass only if every profile was measured (by a real engine, when required).

    A failure, a stand-in engine or a call-accounting mismatch makes the run ``fail``; otherwise
    any cap abstention makes it ``abstained``. Totals only add up profiles that were measured
    completely and keep the timeline walked apart from the audio that reached the model.
    """
    measured = [r for r in records if r.get("outcome") == "measured"]
    stand_ins = [r for r in measured
                 if require_real_engine and not str(r.get("engine_type", "")).startswith("sherpa_onnx")]
    failed = [r for r in records if r.get("outcome") not in ("measured", "abstained")]
    abstained = [r for r in records if r.get("outcome") == "abstained"]
    problems = [f"{r.get('profile')}: {r.get('outcome')}" for r in failed + abstained]
    problems += [f"{r.get('profile')}: engine is not a sherpa_onnx object" for r in stand_ins]
    accounting = [f"{r.get('profile')}: {p}" for r in records if "windows" in r for p in call_accounting_problems(r)]
    problems += accounting
    result = "fail" if failed or stand_ins or accounting else ("abstained" if abstained else "pass")
    summary = {
        "schema": SCHEMA,
        "result": result,
        "problems": problems,
        "network_interfaces": interfaces,
        "uid": os.getuid(),
        "synthetic_input": True,
        "accuracy_claim": "none",
        # Source timeline walked by fully measured profiles, silent-skipped windows included.
        "covered_timeline_seconds": sum(r["source_timeline"]["covered_samples"] for r in measured) // SAMPLE_RATE,
        # Exact engine.process calls; silent-skipped windows are not inference and not counted here.
        "counted_model_calls": sum(r["model_calls"] for r in measured),
        "silent_windows_skipped_without_model": sum(r["windows"]["silent_skipped"] for r in measured),
        # Audio handed to the model (overlap counted twice); smaller than the covered timeline.
        "model_input_seconds": sum(r["windows"]["model_input_samples"] for r in measured) / SAMPLE_RATE,
        "not_measured": [
            "speaker-separation accuracy (synthetic tones, no reference labels)",
            "model cost of all-silent windows (skipped before the model, no inference)",
            "timelines longer than the profiles actually processed (no extrapolation)",
            "the production worker job path (this harness is not wired into the worker)",
            "real speech, GPU, multi-threaded inference or other CPU architectures",
        ],
        "profiles": records,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run(args)
    text = json.dumps(summary, sort_keys=True)
    print(text, flush=True)
    return {"pass": 0, "abstained": 2}.get(summary["result"], 1)


if __name__ == "__main__":
    sys.exit(main())
