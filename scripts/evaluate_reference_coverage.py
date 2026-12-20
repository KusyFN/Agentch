"""Compare fixed Japanese system voices at 2–5 reference recordings per person.

Local, synthetic-only replay. No input audio, persistent profiles, model downloads or network.
Each held-out query is screened once, then scored against nested reference sets with the
same strict matcher. Only aggregate counts leave the experiment.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from itertools import chain
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from agentch.audio import PcmAudio, TARGET_SAMPLE_RATE
from agentch.voice_embedding import EmbeddingBackend
from agentch.voice_match_preview import ConfirmedVoiceTemplate, QueryVoice, preview_recording_match
from agentch.voice_reference_eligibility import PROPOSED_MAX_REFERENCES_PER_PERSON
from agentch.voice_screen import TurnDetector, screen_span
from scripts.evaluate_speaker_screen import (
    Counts, _REFERENCE, _VOICES, _cases, _embed, _render, load_models, synthetic_templates,
)

_ADDITIONAL_REFERENCES = (
    ("机の上に赤い封筒と青い封筒があります。返事を書く前に中身を読んでください。", 155),
    ("次の角を左に曲がって坂道を上ると、右手に大きな建物が見えてきます。", 185),
    ("夕方から強い風が吹きそうなので、洗濯物を早めに取り込みましょう。", 160),
)
_NEW_PROBES = (
    ("道が混んでいたので、隣の駅まで歩いてから、電車で家に帰りました。", 150),
    ("写真は全部で何枚ありますか。横長のものを三つ選んで壁に飾りたいです。", 165),
    ("昼食の前に窓を開けて空気を入れ替えました。食器は棚の中にあります。", 175),
    ("橋を渡ったら川に沿って進んでください。小さな船が何隻も並んでいます。", 190),
    ("古い日記を読み返していたら、小学生の頃に描いた絵が出てきました。", 160),
    ("冷たい水を少しずつ加えて粉を混ぜます。最後に砂糖と塩を入れてください。", 180),
)
_EXTRA_VOICES = ("Grandma", "Grandpa", "Rocko", "Shelley")
REFERENCE_LINES = tuple((text, 170) for text in _REFERENCE) + _ADDITIONAL_REFERENCES
REFERENCE_COUNTS = tuple(range(2, min(len(REFERENCE_LINES), PROPOSED_MAX_REFERENCES_PER_PERSON) + 1))


def _candidate(query: QueryVoice | None, references: list[ConfirmedVoiceTemplate]) -> str | None:
    if query is None:
        return None
    result = preview_recording_match(query, references)
    if result.excluded:
        raise ValueError("synthetic reference set is incomplete")
    return result.candidate_person_id


def compare_sizes(directory: Path, backend: EmbeddingBackend, detector: TurnDetector) -> dict:
    references = [[_render(directory, voice, text, rate) for text, rate in REFERENCE_LINES] for voice in _VOICES[:-1]]
    people = synthetic_templates(backend, references)
    galleries = {size: [t for person in people for t in person[:size]] for size in REFERENCE_COUNTS}
    stats: dict[int, dict[str, Counts]] = {size: {} for size in galleries}
    probes = [[_render(directory, voice, text, rate) for voice in _VOICES] for text, rate in _NEW_PROBES]
    extra = (
        ("unregistered", None, _render(directory, voice, text, rate))
        for voice in _EXTRA_VOICES for text, rate in _NEW_PROBES
    )
    for index, (group, expected, samples) in enumerate(chain(_cases(probes), extra)):
        decision = screen_span(PcmAudio(samples, TARGET_SAMPLE_RATE), detector)
        query = None
        if decision.quality is not None:
            query = replace(_embed(samples, backend).to_query_voice(f"probe-{index}"), span=decision.quality)
        for size, gallery in galleries.items():
            stats[size].setdefault(group, Counts()).add(expected, _candidate(query, gallery))
            if expected is not None:
                # Repeat the same query as an unknown speaker. Do not count this as a new utterance.
                reduced = [t for t in gallery if t.person_id != expected]
                stats[size].setdefault(f"withheld_{group}", Counts()).add(None, _candidate(query, reduced))
    return {
        "fixture": "synthetic_ja_reference_counts_v1",
        "calibrated": False,
        "by_reference_count": {
            str(size): {name: asdict(counts) for name, counts in groups.items()}
            for size, groups in stats.items()
        },
    }


def main() -> None:
    backend, detector = load_models(_VOICES + _EXTRA_VOICES)
    with TemporaryDirectory(prefix="agentch-coverage-") as tmp:
        report = compare_sizes(Path(tmp), backend, detector)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
