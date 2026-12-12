"""Writes a deterministic synthetic validation WAV for scripts/diarization_window_eval.py.

The content is generated voiced-like tones (two different fundamental frequencies standing in
for two "voices") separated by explicit silence. No recorded or downloaded human voice. It is
an input-plumbing fixture: whether a real model separates these tones says nothing about
real speaker-separation quality.

    python scripts/generate_diarization_eval_wav.py OUT.wav [--seconds 150]
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
MAX_SECONDS = 180


def tone(seconds: float, f0: float, seed: int) -> np.ndarray:
    count = int(SAMPLE_RATE * seconds)
    t = np.arange(count) / SAMPLE_RATE
    phase = 2 * np.pi * np.cumsum(f0 * (1.0 + 0.02 * np.sin(2 * np.pi * 5.0 * t))) / SAMPLE_RATE
    signal = sum(np.sin(k * phase) / k for k in range(1, 21))
    signal = signal * (0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t - np.pi / 2) ** 2)
    signal = 0.3 * signal / np.max(np.abs(signal))
    return signal + np.random.default_rng(seed).normal(0.0, 0.0003, count)


def synthetic_pcm(seconds: int) -> np.ndarray:
    """Alternating 8 s turns of tone A (120 Hz) / tone B (210 Hz) with 1 s silences, cut to length."""
    pieces, total, turn = [], 0, 0
    while total < seconds * SAMPLE_RATE:
        piece = tone(8.0, 120.0 if turn % 2 == 0 else 210.0, seed=turn)
        pieces += [piece, np.zeros(SAMPLE_RATE)]
        total += len(piece) + SAMPLE_RATE
        turn += 1
    signal = np.concatenate(pieces)[: seconds * SAMPLE_RATE]
    return np.clip(np.round(signal * 32767), -32768, 32767).astype(np.int16)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=int, default=150)
    args = parser.parse_args(argv)
    if not 1 <= args.seconds <= MAX_SECONDS:
        parser.error(f"--seconds must be in 1..{MAX_SECONDS}")
    with args.out.open("xb") as raw, wave.open(raw, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(synthetic_pcm(args.seconds).astype("<i2").tobytes())
    return 0


if __name__ == "__main__":
    sys.exit(main())
