"""Small Japanese, quote-only answers over the same read tools used by a connector.

Question text can only narrow a read. It cannot select a URL, request original text,
modify state, infer identity, or turn a speaker's words into a verified action.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
import json
import re
from typing import Any

from agentch.daily_recall import JST, purchase_question
from agentch.day_brief import DayBrief
from agentch.textutil import UNTRUSTED_CONTENT_NOTICE, build_snippet, clean_text, normalize_for_search
from agentch.timeutil import local_day_bounds_ms, parse_aware_timestamp, to_ms

Page = dict[str, Any]
Read = Callable[[str, Page], Page]
_MAX_QUOTES = 8
_DISPLAY = str.maketrans("「」［］", "『』〔〕", "".join(chr(c) for c in range(128, 160)))
_DAY = re.compile(r"今日|昨日|[0-9]{4}-[0-9]{2}-[0-9]{2}")
_OVERVIEW = re.compile(
    r"(?:(?:何を?(?:した|しましたか|してた|していた)|何があった|どんな一日だった)(?:っけ|の)?"
    r"|(?:出来事|まとめ|振り返り)(?:を教えて)?)"
)
_CONVERSATION = re.compile(
    r"誰が(?:何を?(?:言った|話した|言いましたか|話しましたか)|(?:何と|何て|なんて)(?:言ってた|言っていましたか))"
    r"(?:っけ|の)?$"
)
_GENERIC_SCOPE = re.compile(r"(?:あの|その|この)?(?:会話|会議|話|件|打ち合わせ)(?:で|について)")
_SUBJECT = re.compile(r"(.+?)(?:の(?:会話|会議|話|件|打ち合わせ)で|について|で)")
_TASKS = re.compile(
    r"(?:(?:(?:自分|私)[がの])?やること|(?:自分|私)の(?:タスク|todo))"
    r"(?:は(?:何だっけ)?|を教えて)"
)
_LEADS = {
    "context": "前後の発言", "variant": "似た表現", "related": "関連する発言",
    "later_item": "後の発言", "later_unspecified": "後の発言・品物は不明",
}


def _conversation_topic(lead: str) -> str | None:
    """An empty topic needs an explicit filter. An unclear scope must never broaden the read."""
    lead = lead.rstrip(" 、,")
    if not lead or _GENERIC_SCOPE.fullmatch(lead):
        return ""
    subject = _SUBJECT.fullmatch(lead)
    if not subject or _DAY.search(lead):
        return None
    value = subject[1].strip()
    if value.startswith("「") and value.endswith("」"):
        value = value[1:-1].strip()
    if not value or any(c in value for c in "「」?。"):
        return None
    return value


def _request(args: Page) -> tuple[str, Page] | None:
    if not args.keys() <= {"question", "day", "topic", "recording_id"}:
        raise ValueError("unsupported filter")
    if any(not isinstance(value, str) or not value.strip() or len(value) > 200 for value in args.values()):
        raise ValueError("invalid question or filter")
    question = normalize_for_search(args["question"].strip()).removesuffix("。").strip()
    day = args.get("day")
    if day is not None and not _DAY.fullmatch(day):
        raise ValueError("invalid date")
    prefix = _DAY.match(question)
    if prefix:
        if day is not None and day != prefix.group():
            raise ValueError("conflicting dates")
        day = prefix.group()
        question = question[prefix.end():]
        # Only a particle attached to the date can be removed. In
        # 今日、はさみの件で and 今日、のりの件で the first kana names the item.
        if question.startswith("は"):
            question = question[1:]
        elif question.startswith("の"):
            rest = question[1:].strip().removesuffix("?").strip()
            if _OVERVIEW.fullmatch(rest) or _CONVERSATION.search(rest):
                question = question[1:]
        question = question.lstrip(" 、,")
    if day and day not in ("今日", "昨日"):
        date.fromisoformat(day)
    recording_id = args.get("recording_id")
    if recording_id is not None and not re.fullmatch("rec_[0-9a-f]{32}", recording_id):
        raise ValueError("invalid recording id")
    topic = args.get("topic")
    phrase = question.removesuffix("?").strip()
    if _TASKS.fullmatch(phrase):
        if day or topic or recording_id:
            raise ValueError("personal tasks are an open list, not a dated recording")
        return "list_my_tasks", {"view": "priorities", "limit": _MAX_QUOTES}
    scope = {"recording_id": recording_id} if recording_id else {}
    conversation = _CONVERSATION.search(phrase)
    if conversation:
        inline = _conversation_topic(phrase[:conversation.start()])
        if inline is None:
            return None
        if inline:
            if topic and normalize_for_search(topic.strip()) != inline:
                raise ValueError("conflicting topics")
            topic = inline
        if recording_id and not day and not topic:
            return "get_transcript", {**scope, "include_evidence": True, "view": "conversation", "limit": _MAX_QUOTES}
        if not day or not (recording_id or topic):
            return None
    elif _OVERVIEW.fullmatch(phrase):
        if not day:
            return None
        if not topic:
            return "recall_day", {**scope, "day": day, "view": "brief"}
    else:
        if not day or not phrase:
            return None
        if topic:
            raise ValueError("conflicting topics")
        # A dated, specific question is passed to the same literal/variant matcher.
        topic = purchase_question(question) if "買" in phrase or "購入" in phrase else phrase
    if topic:
        return "recall_day", {**scope, "day": day, "q": topic, "view": "highlights", "limit": _MAX_QUOTES}
    return "recall_day", {**scope, "day": day, "view": "conversation", "limit": _MAX_QUOTES}


def _moment(value: str) -> datetime:
    stamp = parse_aware_timestamp(value)
    if stamp is None:
        raise ValueError("missing timestamp offset")
    return stamp.astimezone(JST)


def _short_day(page: Page) -> list[Page]:
    # Keep the normal 40-entry key for saved summaries. Do not lose the end of a
    # busy day by slicing the first eight entries from a chronological response.
    sample = DayBrief(to_ms(_moment(page["start"])), _MAX_QUOTES)
    items = {}
    for item in page["results"]:
        sid = item["citation"]["segment_id"]
        items[sid] = item
        sample.consider_quote(sid, to_ms(_moment(item["spoken_within"]["start"])), item["snippet"],
                              is_self=item["speaker"]["relation_to_owner"] == "self")
    return [items[sid] for sid in sample.selected_ids()]


def _quote(text: str) -> str:
    # Do not let multiline text break out of a quoted line or create another citation.
    text = " ".join(clean_text(text).split())
    if not text:
        raise ValueError("empty quotation")
    return "「" + text.translate(_DISPLAY) + "」"


def _speaker(speaker: Page, person: Page | None, recording_number: int) -> str:
    if speaker["relation_to_owner"] == "self":
        return "録音者本人"
    if person:
        return _quote(person["display_name"]) + "（確認済み）"
    if speaker["label"] is None:
        return "話者不明"
    name = _quote(speaker["display_name"]) if speaker["display_name"] else ""
    return f"録音{recording_number}の話者{speaker['label']}{name}"


def _source(citation: Page, recorded_at: str | None, window: Page, revision: str | None) -> Page:
    rid, sid = citation["recording_id"], citation["segment_id"]
    start, end = citation["start_ms"], citation["end_ms"]
    expected = f"agentch:{rid}/segments/{sid}"
    if (not re.fullmatch("rec_[0-9a-f]{32}", rid) or type(sid) is not int or sid < 1 or not 0 <= start < end
            or citation["ref"] != f"{expected}@{start}-{end}ms"
            or revision is not None and not re.fullmatch(rf"{expected}/revisions/[1-9][0-9]*", revision)):
        raise ValueError("invalid citation")
    if recorded_at is not None:
        _moment(recorded_at)
    if window["start"] is not None or window["end"] is not None:
        if recorded_at is None or not _moment(recorded_at) <= _moment(window["start"]) < _moment(window["end"]):
            raise ValueError("invalid speech window")
    return {"ref": citation["ref"], "recording_id": rid, "segment_id": sid,
            "start_ms": start, "end_ms": end, "recorded_at": recorded_at,
            "spoken_within": window, "evidence_ref": revision}


def _deadline_label(due: Page, today: date) -> str:
    if due["date"] is None:
        return "期限不明"
    if due["date_status"] != "trusted" or due["withheld_reason"] is not None:
        raise ValueError("untrusted deadline")
    deadline = date.fromisoformat(due["date"])
    days = (deadline - today).days
    label = "期限超過" if days < 0 else {0: "今日", 1: "明日"}.get(days)
    return f"期限 {deadline.isoformat()}" + (f"・{label}" if label else "")


def _task_lines(page: Page, sources: list[Page]) -> list[str]:
    lines = []
    ids = set()
    today = date.fromisoformat(page["as_of"])
    for key, state, title in (("confirmed", "accepted", "承認済みの約束"),
                              ("needs_review", "pending", "未確認の候補")):
        if page[key]:
            lines.append(title)
        for item in page[key]:
            tid = item["task_id"]
            if (type(tid) is not int or tid < 1 or tid in ids or item["review"]["state"] != state
                    or item["kind"] != "commitment" or item["commitment"] != "explicit"
                    or item["owner_relation"] != "self" or item["owner"] != item["source_speaker"]
                    or not item["source_speaker"]["speaker_id"]
                    or item["source_speaker"]["relation_to_owner"] != "self"):
                raise ValueError("not an owner promise")
            ids.add(tid)
            src = item["source"]
            history = src["evidence"]
            latest = history["latest_revision_version"]
            if latest is None and (history["latest_revision_kind"] is not None
                                   or history["latest_revision_ref"] is not None):
                raise ValueError("inconsistent task evidence")
            if latest is not None and (
                type(latest) is not int or latest < 1 or history["latest_revision_kind"] != "correction_cleared"
                or history["reviewed_revision_version"] != latest
                or not (history["latest_revision_ref"] or "").endswith(f"/revisions/{latest}")
            ):
                raise ValueError("unreviewed evidence")
            evidence = _source(src, src["recorded_at"], src["spoken_within"], history["latest_revision_ref"])
            sources.append({**evidence, "task_id": item["task_id"], "review": state, "speaker": item["source_speaker"]})
            deadline = _deadline_label(item["due"], today)
            recorded = src["recorded_at"]
            when = _moment(recorded).strftime("%Y-%m-%d %H:%M 録音") if recorded else "録音時刻不明"
            lines.append(f"［{len(sources)}］{_quote(item['text'])}（{deadline}、{when}）")
    return lines


def _task_omissions(page: Page, limit: int) -> list[str]:
    """An old reader may ignore the requested view. Never call its first page a priority sample."""
    if page["view"] != "priorities" or page["next_after_id"] is not None:
        raise ValueError("unexpected task view")
    notes = []
    remaining = limit
    for key, label in (("confirmed", "承認済みの約束"), ("needs_review", "未確認の候補")):
        total = page["eligible"][key]
        shown = len(page[key])
        if type(total) is not int or total < 0 or shown != min(remaining, total):
            raise ValueError("invalid task sample")
        remaining -= shown
        if total > shown:
            notes.append(f"ほかに{label}が{total - shown}件あります。")
    return notes


def _speech_lines(page: Page, items: list[Page], sources: list[Page]) -> list[str]:
    lines = []
    recording_numbers: dict[str, int] = {}
    for item in items:
        transcript = item["transcript"]
        revision = transcript["evidence_ref"]
        kind = "human_correction" if revision else "machine_transcript"
        if transcript["source"] != "current" or transcript["superseded"] or transcript["kind"] != kind:
            raise ValueError("not current evidence")
        if "segments" in page:
            text, truncated = build_snippet(item["text"], [])
            recorded_at = page["recorded_at"]
        else:
            text, truncated = item["snippet"], item["snippet_truncated"]
            recorded_at = item["recorded_at"]
        speaker, person = item["speaker"], item["confirmed_person"]
        window = item["spoken_within"]
        source = _source(item["citation"], recorded_at, window, revision)
        number = recording_numbers.setdefault(source["recording_id"], len(recording_numbers) + 1)
        if "segments" in page:
            when = _moment(window["start"]).strftime("%Y-%m-%d %H:%M") if window["start"] else "時刻不明"
        else:
            when = _moment(window["start"]).strftime("%H:%M")
        match = item.get("match", "transcript")
        sources.append({**source, "match": match, "speaker": speaker, "confirmed_person": person,
                        "truncated": truncated})
        notes = [_LEADS.get(match), "訂正済み" if revision else None, "抜粋" if truncated else None]
        labels = " ".join(note for note in notes if note)
        quote = _quote(text)
        if item.get("related_snippet"):
            quote += " … " + _quote(item["related_snippet"])
        lines.append(f"［{len(sources)}］{when}　{_speaker(speaker, person, number)}　{quote} {labels}".rstrip())
    return lines


def _validate_day(page: Page, params: Page) -> str:
    day = date.fromisoformat(page["day"])
    if page["timezone"] != JST.key or params["day"] not in {"今日", "昨日", day.isoformat()}:
        raise ValueError("unexpected calendar day")
    start, end = local_day_bounds_ms(day, JST)
    if (start, end) != (to_ms(_moment(page["start"])), to_ms(_moment(page["end_exclusive"]))):
        raise ValueError("unexpected date window")
    for item in page["results"]:
        window = item["spoken_within"]
        if not start <= to_ms(_moment(window["start"])) < to_ms(_moment(window["end"])) <= end:
            raise ValueError("out-of-day evidence")
        if "recording_id" in params and params["recording_id"] != item["citation"]["recording_id"]:
            raise ValueError("unexpected recording")
    return day.isoformat()


def _check_sample(page: Page, params: Page, entries: list[Page]) -> None:
    """An old API can ignore a new view and return only the first chronological page."""
    omitted, eligible = page["omitted_segments"], page["eligible_segments"]
    if (page["view"] != params["view"] or page["next_offset"] is not None
            or type(omitted) is not int or omitted < 0 or type(eligible) is not int
            or eligible != len(entries) + omitted or len(entries) != min(eligible, params.get("limit", 40))):
        raise ValueError("invalid sample size")
    ids = {entry["citation"]["segment_id"] for entry in entries}
    if len(ids) != len(entries):
        raise ValueError("duplicate evidence")


def _compose(name: str, params: Page, page: Page) -> Page:
    sources: list[Page] = []
    more = None
    notes = []
    day = None
    if name == "list_my_tasks":
        notes = _task_omissions(page, params["limit"])
        lines = _task_lines(page, sources)
        if notes:
            more = {"name": name, "arguments": {}}
        if not lines:
            lines.append("録音者本人の未完了の約束は、確認できる範囲では見つかりませんでした。")
    else:
        if name == "get_transcript":
            items = page["segments"]
            _check_sample(page, params, items)
            if (page["recording_id"] != params["recording_id"]
                    or any(i["citation"]["recording_id"] != page["recording_id"] for i in items)):
                raise ValueError("unexpected recording")
            start = page["recorded_at"]
            heading = _moment(start).strftime("%Y-%m-%d %H:%M 録音開始（日本時間）") if start else "録音時刻不明"
            pinned = {"recording_id": params["recording_id"], "include_evidence": True}
        else:
            day = _validate_day(page, params)
            _check_sample(page, params, page["results"])
            heading = f"{day}（日本時間）の発言"
            pinned = {k: params[k] for k in ("recording_id", "q") if k in params}
            pinned["day"] = day
            items = _short_day(page) if params["view"] == "brief" else page["results"]
            if page["ambiguous_segments"]:
                notes.append(f"日付をまたぐ{page['ambiguous_segments']}区間は対象から外しました。")
        omitted = page["eligible_segments"] - len(items)
        if omitted:
            notes.append(f"ほかに{omitted}区間を省略しました。")
            more = {"name": name, "arguments": pinned}
        lines = [heading, *_speech_lines(page, items, sources)]
        if not sources:
            lines.append("該当する発言を確認できませんでした。")
        if any(s["truncated"] for s in sources):
            notes.append("抜粋した発言は、引用元の全文を確認してください。")
        if any(s["match"] in ("later_item", "later_unspecified") for s in sources):
            lines.append("後の発言だけでは、購入先や誰が買ったかは確定できません。")

    if more and not notes:
        notes.append("続きがあります。")
    status = "partial" if notes else "answered" if sources else "no_evidence"
    return {"status": status, "day": day, "retrieval": page.get("retrieval", name),
            "answer": "\n".join(lines + notes), "sources": sources, "more": more,
            "content_notice": UNTRUSTED_CONTENT_NOTICE}


def answer_question(args: Page, read: Read) -> Page:
    """Produce a cited first answer. A request without a scope never guesses the last recording."""
    try:
        request = _request(args)
        if request is None:
            return {"status": "needs_context", "day": None, "retrieval": None, "sources": [], "more": None,
                    "answer": "一日の記録には日付を、会話には録音IDか日付と話題を指定してください。",
                    "content_notice": UNTRUSTED_CONTENT_NOTICE}
        name, params = request
        return _compose(name, params, read(name, params))
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError, ValueError):
        raise ValueError("invalid question or evidence") from None


def _unique_fields(pairs: list[tuple[str, Any]]) -> Page:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate question field")
    return fields


def parse_question_line(line: str) -> Page:
    """One line only. Reject ambiguous JSON before it can broaden a recording or day filter."""
    if len(line) > 4096 or not line.strip():
        raise ValueError("empty or oversized input")
    line = line.strip()
    args = json.loads(line, object_pairs_hook=_unique_fields) if line.startswith("{") else {"question": line}
    if "question" not in args:
        raise ValueError("missing question")
    return args


def _timestamp(value: str) -> str:
    return _moment(value).replace(tzinfo=None).isoformat(sep=" ", timespec="milliseconds")


def format_answer(answer: Page) -> str:
    """Render the same numbered sources as MCP. Unknown clocks retain only the relative offsets."""
    lines = [answer["answer"]]
    if answer["sources"]:
        lines.extend(("", "出典（日本時間）"))
    for number, source in enumerate(answer["sources"], 1):
        recorded_at, window = source["recorded_at"], source["spoken_within"]
        recorded = f"録音開始 {_timestamp(recorded_at)}" if recorded_at else "録音時刻不明"
        speech = "発言区間不明"
        if window["start"]:
            speech = f"発言区間 {_timestamp(window['start'])} ～ {_timestamp(window['end'])}"
        lines.append(f"［{number}］{recorded}　{speech}")
        lines.append(f"    {source['ref']}")
        if source["evidence_ref"]:
            lines.append(f"    訂正履歴 {source['evidence_ref']}")
    if answer["more"]:
        lines.append("続きの取得方法は --json の more に表示します。")
    return "\n".join(lines)
