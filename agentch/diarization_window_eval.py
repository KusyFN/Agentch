"""Offline multi-window diarization evaluation (v0.2 evaluation harness, not wired in).

Purpose: run one *generated validation* WAV through the existing building blocks end to end
and report bounded, anonymous metadata, so the window/link path can be exercised against the
real local sherpa-onnx engine before anything is wired into the worker.

    validated WAV -> PcmBlock stream -> agentch.pcm_windows -> engine per window
                  -> sample-offset WindowDiarization -> agentch.diarization_window_links

Scope and non-goals:

* Offline only. Not used by the worker, API, MCP server, schema or the short-recording
  adapter (agentch.diarizer_sherpa is reused unchanged). No flag or default changes.
* Input is ONLY a caller-provided, programmatically generated 16 kHz mono 16-bit PCM WAV.
  It is not meant for, and must not be used with, real conversation recordings.
* One recording per run: every window shares one random, never-printed scope string.
  No cross-recording matching, no identity, no embeddings or voiceprints are kept.
* The report holds counts and original sample offsets only: no cluster numbers, labels,
  transcript text, PCM or file paths. Nothing is persisted; no per-window PCM is written.
* Results are provisional until the whole stream is consumed: any error (decoder/EOF,
  cap, engine failure, malformed output) raises and no partial report is returned.
* No quality claim. Synthetic input says nothing about real speaker-separation accuracy.

Offsets: windows are half-open ``[start_sample, end_sample)`` on the original 16 kHz
timeline. Engine turn times (seconds, window-relative) are converted straight to samples
(``round(seconds * 16000)``) rather than via milliseconds, so no precision is lost.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import secrets
import selectors
import signal
import stat
import subprocess
import sys
import time
import wave
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agentch.audio import PcmAudio, samples_to_ms
from agentch.diarization import MAX_DIARIZATION_TURNS, DiarizationError, normalize_pcm, validate_turns
from agentch.diarization_recording_timeline import RecordingTimeline, RecordingTimelineBuilder, TimelineError
from agentch.diarization_window_links import (
    AdjacentWindowLinks,
    WindowDiarization,
    WindowTurn,
)
from agentch.pcm_windows import SAMPLE_RATE, PcmWindow, PcmWindowConfig, iter_pcm_windows
from agentch.streaming_pcm import PcmBlock

# Hard ceilings of this evaluation harness (deliberately small).
MAX_EVAL_SECONDS = 180
MAX_EVAL_SAMPLES = MAX_EVAL_SECONDS * SAMPLE_RATE
DEFAULT_WINDOW_SECONDS = 60
DEFAULT_OVERLAP_SECONDS = 4
DEFAULT_TIMEOUT_SECONDS = 120
MAX_TIMEOUT_SECONDS = 600
DEFAULT_CLUSTER_THRESHOLD = 0.5
WAV_BLOCK_SAMPLES = SAMPLE_RATE  # 1 s per block read from disk
# Header/extra-chunk allowance on top of the PCM payload when checking the file size.
WAV_HEADER_SLACK_BYTES = 64 * 1024
MAX_CHILD_OUTPUT_BYTES = 64 * 1024
# Windows at the smallest allowed stride: 180 s / (1 s window) = 180; bounded by config anyway.
MAX_EVAL_WINDOWS = MAX_EVAL_SECONDS


class EvalInputError(ValueError):
    """Input WAV or option rejected. Messages never contain the file path."""


# --- validated WAV source --------------------------------------------------------------------


class ValidatedWav:
    """Opens a regular 16 kHz mono 16-bit PCM WAV and validates its header against the caps.

    Every check (file type, size, format, declared sample count) happens in ``__enter__``,
    before a single sample is read or any inference starts. ``blocks()`` then yields
    contiguous :class:`PcmBlock` values and fails if the data ends before the declared
    length (truncated file); nothing beyond the declared length is read.
    """

    def __init__(self, path: Path, *, max_samples: int = MAX_EVAL_SAMPLES) -> None:
        if isinstance(max_samples, bool) or not isinstance(max_samples, int) or not 0 < max_samples <= MAX_EVAL_SAMPLES:
            raise EvalInputError(f"max_samples must be in 1..{MAX_EVAL_SAMPLES}")
        self._path = Path(path)
        self._max_samples = max_samples
        self._file: Any = None
        self._wav: Any = None
        self.total_samples = 0

    def __enter__(self) -> ValidatedWav:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(self._path, flags)
        except OSError:
            raise EvalInputError("validation WAV could not be opened (missing, symlink or unreadable)") from None
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise EvalInputError("validation WAV is not a regular file")
            if info.st_size > self._max_samples * 2 + WAV_HEADER_SLACK_BYTES:
                raise EvalInputError("validation WAV file is larger than the sample cap allows")
            self._file = os.fdopen(fd, "rb")
        except BaseException:
            if self._file is None:
                os.close(fd)
            raise
        try:
            self._wav = wave.open(self._file, "rb")
            if self._wav.getcomptype() != "NONE":
                raise EvalInputError("validation WAV must be uncompressed PCM")
            if self._wav.getnchannels() != 1:
                raise EvalInputError("validation WAV must be mono")
            if self._wav.getsampwidth() != 2:
                raise EvalInputError("validation WAV must be 16-bit")
            if self._wav.getframerate() != SAMPLE_RATE:
                raise EvalInputError(f"validation WAV must be {SAMPLE_RATE} Hz")
            frames = self._wav.getnframes()
            if frames <= 0:
                raise EvalInputError("validation WAV declares no samples")
            if frames > self._max_samples:
                raise EvalInputError("validation WAV is longer than the sample cap")
            self.total_samples = frames
        except EvalInputError:
            self.close()
            raise
        except (wave.Error, EOFError, OSError) as exc:
            self.close()
            raise EvalInputError(f"validation WAV header is malformed ({type(exc).__name__})") from None
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        if self._wav is not None:
            self._wav.close()
            self._wav = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def blocks(self, block_samples: int = WAV_BLOCK_SAMPLES) -> Iterator[PcmBlock]:
        if self._wav is None:
            raise RuntimeError("use ValidatedWav as a context manager")
        if isinstance(block_samples, bool) or not isinstance(block_samples, int) or not 0 < block_samples <= WAV_BLOCK_SAMPLES:
            raise EvalInputError(f"block_samples must be in 1..{WAV_BLOCK_SAMPLES}")
        import numpy as np

        wav, remaining, start = self._wav, self.total_samples, 0
        while remaining:
            want = min(block_samples, remaining)
            try:
                data = wav.readframes(want)
            except (wave.Error, EOFError, OSError) as exc:
                raise EvalInputError(f"validation WAV could not be read ({type(exc).__name__})") from None
            if len(data) != want * 2:
                raise EvalInputError("validation WAV ended before its declared length (truncated)")
            samples = np.frombuffer(data, dtype="<i2").astype(np.int16, copy=True)
            yield PcmBlock(start_sample=start, samples=samples)
            start += want
            remaining -= want


# --- per-window inference --------------------------------------------------------------------


def diarize_window(engine: Any, window: PcmWindow, scope: str) -> WindowDiarization:
    """Runs ``engine.process`` (sherpa-onnx offline API shape) on one window.

    Raw output is validated with the same rules as the short adapter
    (:func:`agentch.diarization.validate_turns`; whole result rejected on any malformed turn),
    then converted from window-relative seconds directly to original sample offsets.
    Binding exception text is dropped (it may echo model paths).
    """
    length = window.end_sample - window.start_sample
    audio = normalize_pcm(PcmAudio(window.samples, SAMPLE_RATE), max_samples=length)
    try:
        result = engine.process(audio).sort_by_start_time()
        raw: list[tuple[object, object, object]] = []
        for item in result:
            if len(raw) >= MAX_DIARIZATION_TURNS:
                raise DiarizationError(f"diarizer returned more than {MAX_DIARIZATION_TURNS} turns")
            raw.append((item.start, item.end, item.speaker))
    except DiarizationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise DiarizationError(f"diarizer inference failed ({type(exc).__name__})") from None
    validate_turns(raw, duration_ms=samples_to_ms(length, SAMPLE_RATE))  # raises on malformed output
    turns = []
    for start_s, end_s, speaker in raw:
        start = window.start_sample + round(float(start_s) * SAMPLE_RATE)  # type: ignore[arg-type]
        end = min(window.start_sample + round(float(end_s) * SAMPLE_RATE), window.end_sample)  # type: ignore[arg-type]
        if not window.start_sample <= start < end:
            raise DiarizationError("diarizer turn does not fit the window at sample resolution")
        turns.append(WindowTurn(start, end, int(speaker)))  # type: ignore[call-overload]
    return WindowDiarization(window.index, window.start_sample, window.end_sample, tuple(turns), scope)


# --- evaluation ------------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowSummary:
    index: int
    start_sample: int
    end_sample: int
    first_new_sample: int
    is_tail: bool
    turn_count: int
    cluster_count: int


@dataclass(frozen=True)
class AdjacencySummary:
    left_index: int
    right_index: int
    overlap_start_sample: int
    overlap_end_sample: int
    linked_pairs: int
    unlinked_left_clusters: int  # active in the overlap on the left, left unlinked
    unlinked_right_clusters: int
    status: str  # linked, partial, unknown, or no_active_overlap


@dataclass(frozen=True)
class SpeakerPreviewSummary:
    """Counters of the recording-local anonymous timeline preview (no IDs, labels or segments)."""

    covered_samples: int  # each original sample counted once (first-new ownership)
    segment_count: int
    candidate_count: int  # anonymous chains; NOT a count of distinct people
    linked_nodes: int
    unlinked_nodes: int
    silence_samples: int
    candidate_samples: int
    unknown_unlinked_samples: int
    unknown_overlap_samples: int
    unknown_disagreement_samples: int

    @classmethod
    def from_timeline(cls, timeline: RecordingTimeline) -> SpeakerPreviewSummary:
        return cls(
            timeline.silence_samples + timeline.candidate_samples + timeline.unknown_samples,
            len(timeline.segments), timeline.candidate_count,
            timeline.linked_nodes, timeline.unlinked_nodes, timeline.silence_samples, timeline.candidate_samples,
            timeline.unknown_unlinked_samples, timeline.unknown_overlap_samples, timeline.unknown_disagreement_samples,
        )


@dataclass(frozen=True)
class EvalReport:
    sample_rate: int
    total_samples: int
    window_samples: int
    overlap_samples: int
    engine_calls: int
    windows: tuple[WindowSummary, ...]
    adjacencies: tuple[AdjacencySummary, ...]
    speaker_preview: SpeakerPreviewSummary

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


def _active_clusters(window: WindowDiarization, start: int, end: int) -> set[int]:
    if start >= end:
        return set()
    return {t.cluster for t in window.turns if t.start_sample < end and t.end_sample > start}


def _summarize_link(left: WindowDiarization, right: WindowDiarization, links: AdjacentWindowLinks) -> AdjacencySummary:
    start, end = links.overlap_start_sample, links.overlap_end_sample
    left_active = _active_clusters(left, start, end)
    right_active = _active_clusters(right, start, end)
    unlinked_left = len(left_active - {link.left_cluster for link in links.links})
    unlinked_right = len(right_active - {link.right_cluster for link in links.links})
    if not links.links:
        status = "unknown" if left_active or right_active else "no_active_overlap"
    elif unlinked_left == 0 and unlinked_right == 0:
        status = "linked"
    else:
        status = "partial"
    return AdjacencySummary(
        links.left_index, links.right_index, start, end, len(links.links), unlinked_left, unlinked_right, status
    )


def evaluate_windows(
    blocks: Iterable[Any],
    engine: Any,
    config: PcmWindowConfig,
    *,
    expected_total_samples: int | None = None,
) -> EvalReport:
    """Windows the block stream, diarizes each window once and links direct neighbours.

    Holds at most one window's PCM and the previous window's turn metadata at a time.
    Returns only after the stream was fully consumed without error; any exception
    propagates and no partial report exists. ``expected_total_samples`` (e.g. the WAV
    header) must match exactly what the stream delivered.
    """
    if not isinstance(config, PcmWindowConfig):
        raise EvalInputError("config must be PcmWindowConfig")
    if config.max_source_samples > MAX_EVAL_SAMPLES or config.max_windows > MAX_EVAL_WINDOWS:
        raise EvalInputError("config exceeds the evaluation caps")
    scope = "eval-" + secrets.token_hex(16)  # one recording, never printed
    windows: list[WindowSummary] = []
    adjacencies: list[AdjacencySummary] = []
    previous: WindowDiarization | None = None
    timeline = RecordingTimelineBuilder()  # calls link_adjacent_windows once per adjacent pair
    calls = 0
    total = 0
    for window in iter_pcm_windows(blocks, config):
        calls += 1
        current = diarize_window(engine, window, scope)
        windows.append(
            WindowSummary(
                window.index, window.start_sample, window.end_sample, window.first_new_sample, window.is_tail,
                len(current.turns), len({t.cluster for t in current.turns}),
            )
        )
        total = window.end_sample
        del window  # drop the PCM before the next window is filled
        links = timeline.add(current)
        if previous is not None:
            assert links is not None
            adjacencies.append(_summarize_link(previous, current, links))
        previous = current
    if expected_total_samples is not None and total != expected_total_samples:
        raise EvalInputError("stream length does not match the declared length")
    preview = SpeakerPreviewSummary.from_timeline(timeline.finish())
    if preview.covered_samples != total:
        raise TimelineError("timeline preview does not cover the stream exactly once")
    return EvalReport(
        SAMPLE_RATE, total, config.window_samples, config.overlap_samples, calls, tuple(windows), tuple(adjacencies),
        preview,
    )


def evaluate_wav(path: Path, engine: Any, config: PcmWindowConfig) -> EvalReport:
    with ValidatedWav(path, max_samples=config.max_source_samples) as wav:
        return evaluate_windows(wav.blocks(), engine, config, expected_total_samples=wav.total_samples)


# --- CLI -------------------------------------------------------------------------------------


def _int_range(name: str, low: int, high: int) -> Callable[[str], int]:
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
        prog="diarization_window_eval",
        allow_abbrev=False,
        description="Offline multi-window diarization evaluation on ONE generated validation WAV "
        "(never real recordings). Prints bounded JSON counts/offsets only.",
    )
    parser.add_argument("--wav", required=True, type=Path, help="generated 16 kHz mono 16-bit PCM WAV")
    parser.add_argument("--segmentation-model", required=True, type=Path, help="absolute path to the pyannote .onnx")
    parser.add_argument("--embedding-model", required=True, type=Path, help="absolute path to the embedding .onnx")
    parser.add_argument("--cluster-threshold", type=float, default=DEFAULT_CLUSTER_THRESHOLD)
    parser.add_argument("--max-seconds", type=_int_range("--max-seconds", 1, MAX_EVAL_SECONDS), default=MAX_EVAL_SECONDS)
    parser.add_argument(
        "--window-seconds", type=_int_range("--window-seconds", 1, MAX_EVAL_SECONDS), default=DEFAULT_WINDOW_SECONDS
    )
    parser.add_argument(
        "--overlap-seconds", type=_int_range("--overlap-seconds", 0, MAX_EVAL_SECONDS // 2),
        default=DEFAULT_OVERLAP_SECONDS,
    )
    parser.add_argument(
        "--timeout-seconds", type=_int_range("--timeout-seconds", 1, MAX_TIMEOUT_SECONDS),
        default=DEFAULT_TIMEOUT_SECONDS, help="wall-clock limit for the isolated child (model load + inference)",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> PcmWindowConfig:
    if args.overlap_seconds * 2 > args.window_seconds:
        raise EvalInputError("--overlap-seconds must be at most half of --window-seconds")
    window = args.window_seconds * SAMPLE_RATE
    try:
        return PcmWindowConfig(
            window_samples=window,
            overlap_samples=args.overlap_seconds * SAMPLE_RATE,
            max_source_samples=args.max_seconds * SAMPLE_RATE,
            max_block_samples=WAV_BLOCK_SAMPLES,
            max_windows=MAX_EVAL_WINDOWS,
        )
    except ValueError as exc:
        raise EvalInputError(str(exc)) from None


def build_real_engine(args: argparse.Namespace) -> Any:
    """Loads the real native engine through the unchanged short adapter factory (explicit paths only)."""
    from agentch.diarizer_sherpa import SherpaOnnxOptions, build_sherpa_onnx_diarizer

    options = SherpaOnnxOptions(
        segmentation_model=args.segmentation_model,
        embedding_model=args.embedding_model,
        cluster_threshold=args.cluster_threshold,
        max_audio_seconds=args.window_seconds,
    )
    return build_sherpa_onnx_diarizer(options)._engine  # noqa: SLF001 - reuse the validated native engine


def _fail(reason: str) -> dict[str, Any]:
    return {"result": "fail", "reason": reason}


def run_child(args: argparse.Namespace, engine_factory: Callable[[argparse.Namespace], Any] = build_real_engine) -> dict[str, Any]:
    """Runs in the isolated child. Errors are reported by type/message without paths."""
    try:
        config = config_from_args(args)
        # Validate the input (header caps) before paying for model load.
        with ValidatedWav(args.wav, max_samples=config.max_source_samples) as wav:
            engine = engine_factory(args)
            report = evaluate_windows(wav.blocks(), engine, config, expected_total_samples=wav.total_samples)
    except (EvalInputError, DiarizationError, TimelineError) as exc:
        return _fail(f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 - unknown text may echo paths
        return _fail(type(exc).__name__)
    out = report.to_json_dict()
    out["result"] = "ok"
    out["note"] = "synthetic validation only; counts/offsets are not a quality measure"
    return out


def _limit_child_cpu(seconds: int) -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (seconds + 5, seconds + 10))
    except (ValueError, OSError):
        pass


def run_isolated(child_argv: list[str], timeout_seconds: int, command: list[str] | None = None) -> dict[str, Any]:
    """Runs the evaluation in a separate process with a wall-clock timeout; child stderr is discarded."""
    cmd = command if command is not None else [
        sys.executable, "-c", "from agentch.diarization_window_eval import child_main; raise SystemExit(child_main())",
    ]
    deadline = time.monotonic() + timeout_seconds
    data = bytearray()
    try:
        with subprocess.Popen(
            [*cmd, *child_argv],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as proc:
            assert proc.stdout is not None
            try:
                with selectors.DefaultSelector() as ready:
                    ready.register(proc.stdout, selectors.EVENT_READ)
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not ready.select(remaining):
                            raise subprocess.TimeoutExpired(cmd, timeout_seconds)
                        block = os.read(proc.stdout.fileno(), min(8192, MAX_CHILD_OUTPUT_BYTES + 1 - len(data)))
                        if not block:
                            break
                        data.extend(block)
                        if len(data) > MAX_CHILD_OUTPUT_BYTES:
                            return _fail("child output exceeded the size cap")
                proc.wait(max(0, deadline - time.monotonic()))
            finally:
                if proc.poll() is None:
                    proc.kill()
    except subprocess.TimeoutExpired:
        return _fail(f"timeout after {timeout_seconds}s (model load + inference)")
    except OSError:
        return _fail("child process could not be started or read")
    if proc.returncode == -signal.SIGXCPU:
        return _fail("child exceeded its CPU-time backstop")
    if proc.returncode < 0:
        return _fail(f"child terminated by signal {-proc.returncode}")
    try:
        result = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return _fail(f"child exited {proc.returncode} without a JSON result")
    if not isinstance(result, dict) or result.get("result") not in ("ok", "fail"):
        return _fail("child returned an unexpected result")
    if proc.returncode != 0 and result["result"] == "ok":
        return _fail(f"child exited {proc.returncode}")
    return result


def _emit(result: dict[str, Any]) -> int:
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if result.get("result") == "ok" else 1


def child_main() -> int:
    """Internal subprocess entry; not exposed as a CLI option."""
    args = build_parser().parse_args()
    _limit_child_cpu(args.timeout_seconds)
    return _emit(run_child(args))


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    try:
        config_from_args(args)
    except EvalInputError as exc:
        return _emit(_fail(f"EvalInputError: {exc}"))
    return _emit(run_isolated(argv, args.timeout_seconds))


if __name__ == "__main__":
    sys.exit(main())
