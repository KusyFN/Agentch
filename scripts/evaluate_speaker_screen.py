"""Local macOS evaluation with five fixed Japanese synthetic voices and two pinned models.

Run with python -m scripts.evaluate_speaker_screen. No input recording, network access,
persistent profiles or real users. Only the generated fixtures get simulated human links.
The before/after comparison keeps the matcher, templates and probes fixed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Iterator

import numpy as np

from agentch.audio import PcmAudio, TARGET_SAMPLE_RATE
from agentch.config import DEFAULT_DIARIZER_CLUSTER_THRESHOLD
from agentch.diarizer_sherpa import SherpaOnnxOptions, build_sherpa_onnx_diarizer
from agentch.voice_embedding import EmbeddingBackend, SpanEmbedding, build_sherpa_embedding_backend, embed_wav_span
from agentch.voice_match_preview import (
    Confirmation, ConfirmedVoiceTemplate, SpanQuality, preview_recording_match, preview_voice_match,
)
from agentch.voice_screen import TurnDetector, screen_span
from agentch.wav_span import WavSpan

_SEGMENTATION = "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079"
_EMBEDDING = "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498"
# The last voice is always out of gallery. Eddy and Reed are close rivals on the setup phrase.
_VOICES = ("Kyoko", "Flo", "Eddy", "Reed", "Sandy")
_REFERENCE = (
    "駅の近くにできた新しい図書館まで歩いてみました。入口は公園の反対側にあります。",
    "朝は雨が降っていましたが、お昼には晴れ間が見えてきました。午後から外に出かけます。",
)
_PROBES = (
    "資料は先ほど用意しました。明日の会議までに全員に配っておきます。",
    "今日は近くの商店街で野菜を買いました。夕食の献立は帰ってから考えます。",
    "予定を変更する場合は、午前中に一度連絡をお願いします。こちらでも確認します。",
    "新しいお店の場所は分かりましたか。分からなければ駅の改札まで迎えに行きます。",
)
_EXTRA_PHRASES = (
    "金曜日の午後は小さな荷物が届きます。不在の場合は受付で預かってください。",
    "近所の公園で散歩をしたあと、海沿いの道を歩いて、夕方になってから家に帰りました。",
    "会場に到着したら青い看板の前で待ち合わせましょう。座席の場所も後でお知らせします。",
    "お湯が沸いたら火を止めて、茶葉を入れてから一分ほど待つとおいしくなります。",
    "朝の電車が遅れていました。次は少し早めに家を出て、駅まで自転車で向かいます。",
    "展示会の準備を手伝っていただき、ありがとうございました。残った箱は倉庫に運びます。",
)


@dataclass
class Counts:
    trials: int = 0
    correct: int = 0
    misses: int = 0
    false_ids: int = 0
    correct_unknown: int = 0

    def add(self, expected: str | None, actual: str | None) -> None:
        self.trials += 1
        if actual is None:
            if expected is None:
                self.correct_unknown += 1
            else:
                self.misses += 1
        elif actual == expected:
            self.correct += 1
        else:
            self.false_ids += 1


def _render(directory: Path, voice: str, sentence: str, rate: int) -> np.ndarray:
    path = directory / "line.aiff"
    subprocess.run(
        ["/usr/bin/say", "-v", f"{voice} (日本語（日本）)", "-r", str(rate), "-o", str(path), sentence],
        timeout=30, check=True,
    )
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file",
        "-i", str(path), "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE), "-f", "s16le", "-",
    ], timeout=30)
    path.unlink()
    # Whole 10 ms frames, retaining the original pauses.
    samples = np.frombuffer(raw, dtype="<i2")
    samples = samples[:len(samples) // 160 * 160]
    if not 3 * TARGET_SAMPLE_RATE <= len(samples) <= 15 * TARGET_SAMPLE_RATE:
        raise ValueError("generated utterance outside comparison limits")
    return samples


def _unit_rms(samples: np.ndarray) -> np.ndarray:
    signal = samples.astype(np.float64)
    return signal / np.sqrt(np.mean(signal ** 2))


def _mix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    length = min(len(left), len(right))
    # Equal energy before mixing: a reproducible stress case, without clipping.
    mix = _unit_rms(left[:length]) + _unit_rms(right[:length])
    return np.round(mix * (26000 / np.max(np.abs(mix)))).astype(np.int16)


def _cases(probes: list[list[np.ndarray]]) -> Iterator[tuple[str, str | None, np.ndarray]]:
    rng = np.random.default_rng(6602)
    for index, rows in enumerate(probes):
        for voice, samples in enumerate(rows):
            if voice == len(_VOICES) - 1:
                yield "unregistered", None, samples
            else:
                yield ("close" if voice in (2, 3) else "distinct"), _person(voice), samples
                yield "noise", None, _mix(samples, rng.normal(size=len(samples)))
        others = probes[(index + 1) % len(probes)]
        for a, b in combinations(range(len(_VOICES) - 1), 2):
            yield "overlap", None, _mix(rows[a], others[b])


def _person(index: int) -> str:
    return f"per_{index + 1:032x}"


def _embed(samples: np.ndarray, backend: EmbeddingBackend) -> SpanEmbedding:
    span = WavSpan(0, len(samples), len(samples), samples)
    # The baseline operator pilot assumes a full clean span. Only synthetic probes use
    # this assumption for comparison. The screened branch must also pass screen_span.
    return embed_wav_span(span, 0, span.duration_ms, SpanQuality(span.duration_ms, False, False), backend)


def synthetic_templates(
    backend: EmbeddingBackend, references: list[list[np.ndarray]],
) -> list[list[ConfirmedVoiceTemplate]]:
    """Treat each generated reference as a separate confirmed recording of its fixture voice."""
    people = []
    for voice, samples in enumerate(references):
        templates = []
        for index, clip in enumerate(samples):
            vector = _embed(clip, backend)
            templates.append(ConfirmedVoiceTemplate(
                _person(voice), f"fixture-{voice}-{index}", f"reference-{voice}-{index}", Confirmation.HUMAN_LINK,
                vector.extractor, vector.span, vector.vector,
            ))
        people.append(templates)
    return people


def compare(
    backend: EmbeddingBackend, detector: TurnDetector, references: list[list[np.ndarray]], probes: list[list[np.ndarray]],
) -> dict:
    templates = [t for person in synthetic_templates(backend, references) for t in person]
    stats: dict[str, dict[str, Counts]] = {"baseline": {}, "screened": {}, "strict": {}}
    # Reuse the close probes, now pretending the true speaker is unregistered.
    # This is a separate challenge, not additional independent utterances.
    absent_sibling = {mode: Counts() for mode in stats}
    reasons: Counter[str] = Counter()
    for index, (group, expected, samples) in enumerate(_cases(probes)):
        query = _embed(samples, backend).to_query_voice(f"probe-{index}")
        match = preview_voice_match(query, templates)
        if match.excluded:
            raise ValueError("synthetic reference set is incomplete")
        decision = screen_span(PcmAudio(samples, TARGET_SAMPLE_RATE), detector)
        screened = None
        strict = None
        checked_query = None
        if decision.quality is None:
            reasons[decision.code] += 1
        else:
            checked_query = replace(query, span=decision.quality)
            screened = preview_voice_match(checked_query, templates).candidate_person_id
            checked = preview_recording_match(checked_query, templates)
            reasons[checked.reason] += 1
            strict = checked.candidate_person_id
        stats["baseline"].setdefault(group, Counts()).add(expected, match.candidate_person_id)
        stats["screened"].setdefault(group, Counts()).add(expected, screened)
        stats["strict"].setdefault(group, Counts()).add(expected, strict)
        if group == "close":
            reduced = [t for t in templates if t.person_id != expected]
            absent_sibling["baseline"].add(None, preview_voice_match(query, reduced).candidate_person_id)
            for mode, matcher in (("screened", preview_voice_match), ("strict", preview_recording_match)):
                proposal = None if checked_query is None else matcher(checked_query, reduced).candidate_person_id
                absent_sibling[mode].add(None, proposal)
    return {
        "fixture": "synthetic_ja_v1", "reference_clips": len(templates), "calibrated": False,
        "results": {mode: {name: asdict(c) for name, c in groups.items()} for mode, groups in stats.items()},
        "strict_reasons": dict(reasons), "unregistered_lookalike": {k: asdict(v) for k, v in absent_sibling.items()},
    }


def load_models(voices: tuple[str, ...]) -> tuple[EmbeddingBackend, TurnDetector]:
    installed = subprocess.check_output(["/usr/bin/say", "-v", "?"], timeout=15, text=True)
    if not all(f"{v} (日本語（日本）)" in installed for v in voices):
        raise RuntimeError("the requested Japanese system voices must be available")
    segmentation = Path(os.environ["AGENTCH_EVAL_SEGMENTATION_MODEL"])
    embedding = Path(os.environ["AGENTCH_EVAL_EMBEDDING_MODEL"])
    with segmentation.open("rb") as model:
        if hashlib.file_digest(model, "sha256").hexdigest() != _SEGMENTATION:
            raise ValueError("unexpected segmentation model")
    backend = build_sherpa_embedding_backend(embedding, _EMBEDDING)
    detector = build_sherpa_onnx_diarizer(SherpaOnnxOptions(
        segmentation, embedding, DEFAULT_DIARIZER_CLUSTER_THRESHOLD, 15,
    ))
    return backend, detector


def main() -> None:
    backend, detector = load_models(_VOICES)
    with TemporaryDirectory(prefix="agentch-voices-") as tmp:
        root = Path(tmp)
        references = [[_render(root, v, text, 170) for text in _REFERENCE] for v in _VOICES[:-1]]
        result = {}
        for name, sentences in (("initial", _PROBES), ("additional", _EXTRA_PHRASES)):
            probes = [
                [_render(root, v, text, 155 + 10 * (i % 4)) for v in _VOICES] for i, text in enumerate(sentences)
            ]
            result[name] = compare(backend, detector, references, probes)
    print(json.dumps(result, ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
