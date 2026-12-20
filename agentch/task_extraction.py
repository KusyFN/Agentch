"""Rule-based extraction of task candidates from transcript segments.

This is deliberately conservative and local: no LLM sees the transcript, so
instructions hidden in speech cannot steer extraction. Every candidate keeps
its source segment and states whether the commitment was explicit or
uncertain. Owners are speaker labels (never names) and are set only for an
unhedged first-person commitment by a labeled speaker.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from zoneinfo import ZoneInfo

from agentch.timeutil import from_ms

# Patterns run on NFKC-normalized text, so full-width ？！ and digits appear as ASCII.
_COMMIT_JA = re.compile(
    r"(?:やります|やっておきます|やっときます|しておきます|しときます|対応します|送ります|送っておきます|"
    r"確認します|連絡します|準備します|提出します|作成します|作ります|共有します|手配します|まとめます|"
    r"調べます|予約します|返信します)"
)
# "I will not ..." / "I'll never ..." is a refusal, not a commitment.
_NOT_NEGATED = r"(?!\s+(?:not|never)\b)"
_COMMIT_EN_SINGULAR = re.compile(
    r"\bI(?:['’]ll| will|['’]m going to| am going to)\b" + _NOT_NEGATED, re.IGNORECASE
)
_COMMIT_EN_PLURAL = re.compile(
    r"\bwe(?:['’]ll| will|['’]re going to| are going to)\b" + _NOT_NEGATED, re.IGNORECASE
)
_REQUEST = re.compile(
    r"(?:してください|して下さい|(?<!よろしく)(?<!宜しく)お願いします|お願いできますか|お願いできる|"
    r"してもらえますか|してもらえる|しておいて|しといて|\bcan you\b|\bcould you\b|\bplease\b)",
    re.IGNORECASE,
)
_DEADLINE = re.compile(r"(?:までに|締め切り|締切|期限|\bdeadline\b|\bdue\b)", re.IGNORECASE)
_HEDGE = re.compile(
    r"(?:かも|たぶん|多分|おそらく|検討|できれば|できたら|と思います|と思う|予定|つもり|"
    r"\bmaybe\b|\bmight\b|\bprobably\b|\btry to\b|\bI think\b|\bhopefully\b)",
    re.IGNORECASE,
)
_THIRD_PARTY_SUBJECT = re.compile(
    # A name-like subject can follow a date or topic. Keep first-person forms such as 当方が.
    r"[一-龯々ァ-ヶー]{2,12}(?<!自分)(?<!当方)(?<!私)(?<!僕)(?<!俺)が|"
    r"^(?:[一-龯々ァ-ヶー]{1,12}(?:さん|くん|様|氏)?|[A-Z])\s*:|"
    r"(?:(?:私|わたし|僕|ぼく|俺|おれ)(?:たち|達|ら)|我々|われわれ)(?:は|で|が)|"
    r"(?:さん|くん|君|様|部長|課長|先生|母|父|兄|姉|弟|妹|両親|彼女?|同僚|上司|友人|友達|"
    r"担当者|先方|相手|配信者|出演者|司会者)(?:が|は|によると|によれば)|\b(?:he|she|they)(?:['’]ll| will)\b",
    re.IGNORECASE,
)
_QUESTION = re.compile(r"(?:か|\?)[。.!]*\s*$")
# A playback introduction may be a separate sentence in the same provider chunk.
# Avoid suppressing the object of a real promise such as 動画を送ります.
_PLAYBACK = re.compile(
    r"(?:動画|テレビ|ラジオ|放送|配信|YouTube)(?:で|から|内で|の(?:中|声|音(?!声|量|質|楽)|"
    r"(?:音声|切り抜き)(?!を[^。!?\n]{0,24}(?:送ります|共有します|提出します|確認します))|"
    r"台詞|セリフ|せりふ|発言|ナレーション))"
    r"|(?:動画|テレビ|ラジオ|配信)を(?:再生|流し|流す)|[\[【](?:動画|テレビ|音声|配信)[\]】]"
    r"|\b(?:in the video|on TV|on the radio|video playback)\b", re.IGNORECASE,
)
_READ_ALOUD = re.compile(
    r"(?:メッセージ|返事|メール|手紙|台本|コメント)を(?:今から)?(?:読みます|読み上げ|読んでみ|代読)"
)
_REPORT_TAIL = re.compile(
    r"(?:って|と)(?:[、, ]?[一-龯々ァ-ヶー]{1,12}(?:さん|くん|様)?(?:が|は|から))?"
    r"(?:言[っい]|話し|聞[いき]|伝え|書[いき]|返事|連絡|のこと|いう(?:話|こと|内容))"
)
_BACK_REFERENCE = re.compile(r"(?:これ|今の|さっきの)(?:は|が).{0,20}(?:セリフ|台詞|発言|音声|メッセージ)")
_AFTER_BREAK = re.compile(r"[。!?\n]\s*(?:" + _REPORT_TAIL.pattern + "|" + _BACK_REFERENCE.pattern + ")")
# Match the report after a predicate. Plain と can instead mean "with" (友人と話してから) or
# belong to an adverb (ちゃんと連絡します).
_AFTER_PREDICATE = re.compile(r"(?:ます|です)[、, ]?" + _REPORT_TAIL.pattern)
# Transcription can split an introduction or reporting clause from the quotation. Inspect only
# the immediate neighbor in the same recording, using the original chunk timeline.
ATTRIBUTION_GAP_MS = 10_000

# FR-06.1 boundary guards. These are surface-form markers only, not sentiment or intent
# inference. A sentence with only a refusal or a finished report (no commitment/request
# form) is not a task. Any guard alongside a commitment/request form keeps the candidate
# but makes it uncertain with no speaker-derived owner, so it never reaches follow-ups.
_REFUSAL = re.compile(
    # Polite negative ～ません, excluding set phrases that are not refusals (すみません,
    # 構いません, ありません, わかりません) and obligation (いけません, なりません).
    r"(?<!すみ)(?<!かまい)(?<!構い)(?<!あり)(?<!かり)(?<!いけ)(?<!なり)ません(?!か|でした)"
    r"|(?:しない|やらない)(?:です)?(?![とでか])"
    r"|\b(?:I|we)(?:['’]ll| will) (?:not|never)\b|\b(?:I|we) won['’]t\b"
    r"|\b(?:I|we) (?:can['’]t|cannot|can not)\b|\b(?:I['’]m|I am|we['’]re|we are) not going to\b",
    re.IGNORECASE,
)
_COMPLETED = re.compile(
    # Past polite ～ました, excluding acknowledgements (わかりました, 承知しました, ...).
    r"(?<!かり)(?<!承知し)(?<!了解し)(?<!かしこまり)(?<!ござい)ました(?!か)|済み|済んで"
    r"|\balready\b|\b(?:I|we)(?:['’]ve| have) (?:just )?(?:\w+ed|sent|done|made|written)\b"
    # Plain past with an unambiguously past-only form (not "read"/"put", which double as present).
    r"|\b(?:I|we) (?:just )?(?:sent|submitted|finished|completed|delivered|emailed|shared|did)\b",
    re.IGNORECASE,
)
# A finished remark that reports a change (e.g. a moved deadline) is kept as uncertain.
_CHANGE = re.compile(
    r"変更|変わ|延期|延び|前倒し|\b(?:changed|moved|postponed|pushed back|rescheduled)\b", re.IGNORECASE
)
_REPORTED = re.compile(
    r"[「」『』\"“”]|って言|と言って|と言われ|とのこと|と聞(?:い|き)|って[。.!?]*\s*$|\b(?:said|says|told)\b",
    re.IGNORECASE,
)
_CONDITIONAL = re.compile(r"もし|(?<![ばけ])なら(?![なず])|\bif\b|\bunless\b|\bwould\b|\bin case\b", re.IGNORECASE)
_REVERSAL = re.compile(
    r"やっぱ|やはり|取り消|\bactually\b|\binstead\b|\bnever ?mind\b|\bscratch that\b", re.IGNORECASE
)


@dataclass(frozen=True)
class _Guards:
    not_actionable_marker: bool  # refusal or finished report
    change: bool
    ambiguous: bool  # quoted, conditional, superseded, or mixed with refusal/finished


def _guards(normalized: str) -> _Guards:
    negative_or_done = bool(_REFUSAL.search(normalized) or _COMPLETED.search(normalized))
    ambiguous = negative_or_done or bool(
        _REPORTED.search(normalized) or _AFTER_PREDICATE.search(normalized)
        or _CONDITIONAL.search(normalized) or _REVERSAL.search(normalized)
    )
    return _Guards(negative_or_done, bool(_CHANGE.search(normalized)), ambiguous)
_SENTENCE_BREAK = re.compile(r"(?<=[。！？!?])\s*|(?<=\.)\s+|\n+")

# Match a complete stated year first. Even an invalid full date must not be retried
# as a shorter month/day with a guessed year.
_CALENDAR_EXPRESSION = re.compile(
    r"(?P<explicit>(?<!\d)\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日"
    r"|(?<!\d)\d{4}-\d{1,2}-\d{1,2}(?!\d)|(?<![\d/])\d{4}/\d{1,2}/\d{1,2}(?![\d/]))"
    r"|(?P<month_day>(?<!\d)\d{1,2}月\d{1,2}日|(?<![\d/])\d{1,2}/\d{1,2}(?![\d/]))"
    r"|(?P<relative>明後日|あさって|明日|あした|今日|本日|\btomorrow\b|\btoday\b)",
    re.IGNORECASE,
)
_DUE_AFTER = re.compile(r"\s*(?:まで|(?:が|を|は)?(?:締め切り|締切|期限))")
_DUE_BEFORE = re.compile(r"(?:締め切り|締切|期限)(?:は|が|を|:)?\s*$")
_TOPIC_DATE = re.compile(r"\s*の(?:会議|打ち合わせ|打合せ|資料|議事録|録音|動画|見積書|請求書|注文|イベント)")
_RELATIVE_DAY_OFFSETS = {"明後日": 2, "あさって": 2, "明日": 1, "あした": 1, "今日": 0, "本日": 0, "tomorrow": 1, "today": 0}
_VAGUE_DUE = re.compile(
    r"[月火水木金土日]曜日?|来週|今週|週末|月末|来月|今月中|"
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|next week|end of (?:the )?month)\b",
    re.IGNORECASE,
)
# A month/day earlier than the recording by more than this is assumed to mean next year.
_YEAR_ROLLOVER_GRACE = timedelta(days=30)


@dataclass(frozen=True)
class SegmentText:
    segment_id: int
    text: str
    speaker_label: str | None
    # Window of the containing chunk on the original recording timeline. Speech time is
    # known only to this precision; segment offsets inside a chunk are not individual
    # utterance timestamps.
    chunk_start_ms: int
    chunk_end_ms: int


@dataclass(frozen=True)
class DueReference:
    """The recording start used to resolve "明日" or "12月15日". Untrusted times never resolve dates."""

    occurred_at_ms: int
    trusted: bool
    tz: ZoneInfo


# How the calendar date used to resolve a recording-time-dependent due date was obtained.
# Stored in task_candidates.due_date_reference; NULL there means the row predates schema 4.
REFERENCE_CHUNK_LOCAL_DATE = "chunk_local_date"
REFERENCE_UNKNOWN_RECORDING_TIME = "unknown_recording_time"
REFERENCE_CHUNK_SPANS_LOCAL_MIDNIGHT = "chunk_spans_local_midnight"


@dataclass(frozen=True)
class DueInfo:
    text: str | None
    date: date | None
    basis: str | None  # explicit_date | month_day_year_inferred | relative_to_recording_time
    # Set only for expressions that depend on the recording date (relative or month/day);
    # one of the REFERENCE_* values. None for explicit dates, vague phrases and no due.
    reference: str | None = None


@dataclass(frozen=True)
class ReferenceDate:
    date: date | None
    reference: str


def chunk_reference_date(reference: DueReference, chunk_start_ms: int, chunk_end_ms: int) -> ReferenceDate:
    """Local calendar date on which the chunk was spoken, or None when it is not known for one day.

    A chunk is only known to have been spoken somewhere in [start, end). If that window
    crosses local midnight, "明日" could mean either of two dates, so no date is derived.
    """
    if not reference.trusted:
        return ReferenceDate(None, REFERENCE_UNKNOWN_RECORDING_TIME)
    first_day = from_ms(reference.occurred_at_ms + chunk_start_ms).astimezone(reference.tz).date()
    last_instant_ms = reference.occurred_at_ms + max(chunk_start_ms, chunk_end_ms - 1)  # end is exclusive
    last_day = from_ms(last_instant_ms).astimezone(reference.tz).date()
    if first_day != last_day:
        return ReferenceDate(None, REFERENCE_CHUNK_SPANS_LOCAL_MIDNIGHT)
    return ReferenceDate(first_day, REFERENCE_CHUNK_LOCAL_DATE)


@dataclass(frozen=True)
class TaskCandidateDraft:
    segment_id: int
    text: str
    kind: str  # commitment | request | deadline
    commitment: str  # explicit | uncertain
    owner_label: str | None
    due: DueInfo


_NO_DUE = DueInfo(None, None, None)


_QUOTE_OPEN = "「『“"
_QUOTE_CLOSE = "」』”"
_QUOTE_STRAIGHT = "\"＂"


def _inside_quote(text: str) -> bool:
    """True when `text` ends inside an unclosed quotation (unmatched closers are ignored)."""
    depth, straight_open = 0, False
    for char in text:
        if char in _QUOTE_OPEN:
            depth += 1
        elif char in _QUOTE_CLOSE:
            depth = max(0, depth - 1)
        elif char in _QUOTE_STRAIGHT:
            straight_open = not straight_open
    return depth > 0 or straight_open


def split_sentences(text: str) -> list[str]:
    """Splits at sentence ends, but never inside a quotation within this text.

    A multi-sentence quotation therefore stays one sentence with its reporting frame,
    so the quote guard applies to every commitment inside it. Adjacent segments are
    checked separately for speech attribution.
    """
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_BREAK.finditer(text):
        if _inside_quote(text[start : match.start()]):
            continue
        if piece := text[start : match.start()].strip():
            sentences.append(piece)
        start = match.end()
    if tail := text[start:].strip():
        sentences.append(tail)
    return sentences


def extract_task_candidates(segments: Iterable[SegmentText], reference: DueReference) -> list[TaskCandidateDraft]:
    """Process one recording in timeline order with a one-segment lookahead."""
    drafts: list[TaskCandidateDraft] = []
    remaining = iter(segments)
    previous = None
    segment = next(remaining, None)
    while segment is not None:
        following = next(remaining, None)
        reference_date = chunk_reference_date(reference, segment.chunk_start_ms, segment.chunk_end_ms)
        before = after = None
        if previous is not None and segment.chunk_start_ms - previous.chunk_end_ms <= ATTRIBUTION_GAP_MS:
            before = previous.text
        if following is not None and following.chunk_start_ms - segment.chunk_end_ms <= ATTRIBUTION_GAP_MS:
            after = following.text
        external = external_speech_context(segment.text, before, after)
        for sentence in split_sentences(segment.text):
            draft = _classify_sentence(segment, sentence, reference_date, external=external)
            if draft is not None:
                drafts.append(draft)
        previous, segment = segment, following
    return drafts


def has_playback_cue(segment_text: str) -> bool:
    return bool(_PLAYBACK.search(unicodedata.normalize("NFKC", segment_text)))


def external_speech_context(text: str, previous: str | None, following: str | None) -> bool:
    """Withhold the segment when explicit attribution crosses a sentence or chunk boundary.

    The caller supplies only adjacent chunks within ATTRIBUTION_GAP_MS. A future playback
    introduction does not describe an earlier promise, and a closed quote does not carry forward.
    """
    normalized = unicodedata.normalize("NFKC", text)
    if _PLAYBACK.search(normalized) or _READ_ALOUD.search(normalized) or _AFTER_BREAK.search(normalized):
        return True
    if previous:
        prior = unicodedata.normalize("NFKC", previous)
        tail = _SENTENCE_BREAK.split(prior.rstrip("。.!? \n"))[-1]
        if _inside_quote(prior) or _PLAYBACK.search(tail) or _READ_ALOUD.search(tail):
            return True
    if following:
        lead = unicodedata.normalize("NFKC", following).lstrip(" 」』”\"、,\n")
        if _REPORT_TAIL.match(lead) or _BACK_REFERENCE.match(lead):
            return True
    return False


def explicit_speaker_promise(sentence: str) -> bool:
    """A historical explicit flag alone cannot prove that the speaker made an unhedged promise."""
    return speaker_owns_sentence(sentence) and not _HEDGE.search(unicodedata.normalize("NFKC", sentence))


def speaker_owns_sentence(sentence: str) -> bool:
    """True when the sentence is a first-person commitment, so its owner is the segment's speaker.

    Used at extraction time and again when an admin reassigns a segment's speaker,
    so a task owner is only ever derived from the speaker by this one rule.
    """
    normalized = unicodedata.normalize("NFKC", sentence)
    # Japanese commitments usually omit the subject; the speaker is the implied actor.
    first_person_commitment = bool(_COMMIT_JA.search(normalized) or _COMMIT_EN_SINGULAR.search(normalized))
    third_party = bool(_THIRD_PARTY_SUBJECT.search(normalized))
    question = bool(_QUESTION.search(normalized))
    # Quoted, conditional, superseded or mixed refusal/finished speech never gets a
    # speaker-derived owner, at extraction or on a later admin speaker reassignment.
    ambiguous = _guards(normalized).ambiguous
    return first_person_commitment and not (third_party or question or ambiguous or _PLAYBACK.search(normalized))


def _classify_sentence(
    segment: SegmentText, sentence: str, reference: ReferenceDate, *, external: bool,
) -> TaskCandidateDraft | None:
    normalized = unicodedata.normalize("NFKC", sentence)
    first_person_commitment = bool(_COMMIT_JA.search(normalized) or _COMMIT_EN_SINGULAR.search(normalized))
    group_commitment = bool(_COMMIT_EN_PLURAL.search(normalized))
    if first_person_commitment or group_commitment:
        kind = "commitment"
    elif _REQUEST.search(normalized):
        kind = "request"
    elif _DEADLINE.search(normalized):
        kind = "deadline"
    else:
        return None

    guards = _guards(normalized)
    if kind == "deadline" and guards.not_actionable_marker and not guards.change:
        # Only a refusal or a finished report that happens to mention a deadline.
        return None

    third_party = bool(_THIRD_PARTY_SUBJECT.search(normalized))
    hedged = bool(_HEDGE.search(normalized))
    question = bool(_QUESTION.search(normalized))
    is_explicit = kind == "commitment" and not (third_party or hedged or question or guards.ambiguous or external)
    speaker_owns_it = not external and speaker_owns_sentence(sentence)
    return TaskCandidateDraft(
        segment_id=segment.segment_id,
        text=sentence,
        kind=kind,
        commitment="explicit" if is_explicit else "uncertain",
        owner_label=segment.speaker_label if speaker_owns_it else None,
        due=find_due(normalized, reference),
    )


def _deadline_expression(text: str) -> re.Match[str] | None:
    """Prefer a single explicit deadline over dates mentioned as context."""
    candidates = []
    marked = []
    previous_end = 0
    for match in _CALENDAR_EXPRESSION.finditer(text):
        # Each prefix is scanned once even in a long transcript containing many dates.
        preceded_by_deadline = _DUE_BEFORE.search(text, previous_end, match.start())
        previous_end = match.end()
        if _TOPIC_DATE.match(text, match.end()):
            continue
        candidates.append(match)
        if _DUE_AFTER.match(text, match.end()) or preceded_by_deadline:
            marked.append(match)
    possible = marked or candidates
    return possible[0] if len(possible) == 1 else None


def still_matches_deadline(sentence: str, stored_expression: str | None) -> bool:
    """A personal reminder cannot rely on a date the current extractor would not choose."""
    match = _deadline_expression(unicodedata.normalize("NFKC", sentence))
    return match is not None and match.group() == stored_expression


def find_due(normalized_text: str, reference: ReferenceDate) -> DueInfo:
    """Find a single due expression, leaving competing dates unresolved.

    Dates that depend on the recording time are resolved only from a trusted chunk that
    lies within one local day; otherwise date and basis stay None and only text is kept.
    """
    reference_date = reference.date

    match = _deadline_expression(normalized_text)
    if match and match.lastgroup == "explicit":
        year, month, day = map(int, re.findall(r"\d+", match.group()))
        return DueInfo(match.group(), _safe_date(year, month, day), "explicit_date")

    if match and match.lastgroup == "month_day":
        if reference_date is None:
            return DueInfo(match.group(0), None, None, reference.reference)
        month, day = map(int, re.findall(r"\d+", match.group()))
        inferred = _infer_year(month, day, reference_date)
        return DueInfo(
            match.group(0), inferred, "month_day_year_inferred" if inferred else None, reference.reference
        )

    if match and match.lastgroup == "relative":
        if reference_date is None:
            return DueInfo(match.group(0), None, None, reference.reference)
        offset = _RELATIVE_DAY_OFFSETS[match.group(0).lower()]
        return DueInfo(
            match.group(0), reference_date + timedelta(days=offset), "relative_to_recording_time", reference.reference
        )

    if match := _VAGUE_DUE.search(normalized_text):
        return DueInfo(match.group(0), None, None)
    return _NO_DUE


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _infer_year(month: int, day: int, reference_date: date) -> date | None:
    candidate = _safe_date(reference_date.year, month, day)
    if candidate is not None and candidate < reference_date - _YEAR_ROLLOVER_GRACE:
        candidate = _safe_date(reference_date.year + 1, month, day)
    return candidate
