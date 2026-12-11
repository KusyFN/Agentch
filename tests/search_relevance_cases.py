"""Synthetic, labeled Japanese fixture for comparing search order=time with order=relevance.

Every text is invented. Labels describe literal evidence only: 'focused' marks the segment a
reader scanning for the literal query would want first, 'scattered' a segment that merely
contains the terms. Nothing here asserts meaning, intent or polarity.

Each 'focused' segment is recorded EARLIER than its distractors, so the default newest-first
order puts a distractor on top. The fixture is therefore deliberately adversarial to the
default order and tiny: it checks that the rank keys behave as specified, and it is NOT a
representative benchmark of search quality on real conversations.
"""

from __future__ import annotations

from dataclasses import dataclass

OLD = "2026-11-22T10:00:00+09:00"
NEW = "2026-11-30T10:00:00+09:00"


@dataclass(frozen=True)
class Doc:
    key: str
    text: str
    recorded_at: str
    label: str  # 'focused' | 'scattered' | 'literal' (matches; no rank claim) | 'non_match'


@dataclass(frozen=True)
class Case:
    name: str
    query: str
    docs: tuple[Doc, ...]
    # Expected first result under order=relevance; None = no ranking claim for this case.
    relevance_top: str | None
    # True for documented limitations: the ranking is literal and is expected to lose here.
    limitation: bool = False


CASES: tuple[Case, ...] = (
    Case(
        "spacing_joined_phrase",  # spaced query, unspaced transcript
        "見積書 送付",
        (
            Doc("focused", "見積書送付の件です", OLD, "focused"),
            Doc("scattered", "見積書は机の上、送付先は未定です", NEW, "scattered"),
        ),
        "focused",
    ),
    Case(
        "spacing_width_variant_phrase",  # full-width query, spaced transcript
        "Ｑ３　レポート",
        (
            Doc("focused", "Q3 レポート提出は金曜です", OLD, "focused"),
            Doc("scattered", "Q3の数字は後で、レポートは来月に回します", NEW, "scattered"),
        ),
        "focused",
    ),
    Case(
        "one_character_query",
        "鍵",
        (
            Doc("focused", "鍵をなくした", OLD, "focused"),
            Doc("scattered", "帰り道にカフェで長く話して、最後に鍵のことも少し話した", NEW, "scattered"),
        ),
        "focused",
    ),
    Case(
        "noise_like_distractor",
        "会議 資料",
        (
            Doc("focused", "会議資料を共有します", OLD, "focused"),
            Doc("scattered", "えーと会議、あー、うん、そう、えー資料、まあ", NEW, "scattered"),
        ),
        "focused",
    ),
    Case(
        "tight_window_without_phrase",
        "予算 承認",
        (
            Doc("focused", "予算の承認は金曜", OLD, "focused"),
            Doc("scattered", "予算の話から始めて、雑談のあとで最後に承認の確認", NEW, "scattered"),
        ),
        "focused",
    ),
    Case(
        # Limitation: filler syllables are dense literal matches and outrank real words.
        "filler_beats_content_one_char",
        "え",
        (
            Doc("content", "えきまえで待ち合わせ", NEW, "literal"),
            Doc("filler", "えーと、えー、え", OLD, "literal"),
        ),
        "filler",
        limitation=True,
    ),
    Case(
        # Negation is not understood: both match literally; no polarity is inferred.
        "negation_not_interpreted",
        "契約",
        (
            Doc("negated", "契約しないことにした", NEW, "literal"),
            Doc("affirmed", "契約した", OLD, "literal"),
        ),
        None,
    ),
    Case(
        # No reading equivalence: kanji query does not match a kana spelling.
        "no_reading_equivalence",
        "橋",
        (Doc("kana", "はしを渡った", NEW, "non_match"),),
        None,
    ),
)

# Corrected-away word: the original says 明日, the human correction says 来週.
CORRECTED_ORIGINAL = "明日の打ち合わせは中止"
CORRECTED_TEXT = "来週の打ち合わせは中止"
