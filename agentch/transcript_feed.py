"""Opt-in incremental transcript feed for one personal assistant (schema 20, docs/transcript-feed.md).

A scheduled reader (for example an hourly job of a personal assistant) asks "which transcripts were completed
since my checkpoint?" and gets them in completion order, independent of when the audio was recorded, so a
recording that finished late (including a one-hour bundle recorded hours earlier) still arrives. There is no
search term and no date filter.

Contract in short:

* Position: the durable completion cursor transcript_feed_events.seq, appended by a database trigger in the same
  transaction that finalizes a transcript (agentch.db.TRANSCRIPT_FEED_SCHEMA), together with a random event_id.
  Cursors are opaque to clients and have three forms: ``tfc2_<feed hex>_<seq>_<event>`` ("everything up to and
  including event seq"), ``..._<seq>_<event>_<start_ms>_<segment_id>`` ("event seq up to and including that
  segment") and ``..._<seq>_<event>_<start_ms>_<segment_id>_<chars>_<revision>`` ("event seq, and of that segment
  the first ``chars`` code points of its text at that revision"; 0 = never revised). ``<event>`` is the 32 hex of
  the event_id at ``seq`` (``0`` only for seq 0, "before the first event"); a read verifies it, so a restored
  older archive that refilled the seq with another event refuses the cursor instead of skipping that event.
* Source validity: every item names its event (``source_id``) and the recording's current ``source_version``, a
  random value the database replaces whenever anything the feed delivers for that recording changes. read_validity
  answers, for stored source ids, only the current version and whether the source is available, erased,
  unavailable or unknown; it never reads text, so a reader can find stale summaries without re-reading anything.
* Reads are read-only (agentch.db.read_snapshot) and deterministic: events ascending by seq, segments ascending by
  (start_ms, id). Replaying a cursor returns the same events and segments, except where an admin corrected or
  erased text in between: text is hydrated from the archive at read time and never copied into the feed.
* Payload: the whole current text of every live segment plus curated projections of stored consumer-facing
  facts, built with the read API's own views (agentch.api.views) so the clock, speaker and transcript semantics
  are the canonical ones. Never audio, file names, paths, tokens, content hashes, voice artifacts, private person
  attributes, admin notes or erased text, and no field the archive does not store.
* Head/bootstrap returns cursors only, never text. A credential's activation cursor is the feed head when its
  rotation chain was first activated, and cursors below it are refused, so activation never backfills older
  transcripts, and a rotation keeps the reader's saved cursor valid.
* Size: a page holds at most ``limit`` recordings, MAX_PAGE_SEGMENTS segments and ``max_text_bytes`` UTF-8 bytes
  of text. A recording that does not fit is split between segments (``complete`` false, the next page continues
  it). A segment whose text does not fit an otherwise empty page is split between code points: each part says
  where it starts (``text_offset``) and whether it ends the text (``text_final``), and the parts concatenate to the
  exact text. Nothing is truncated, withheld or skipped.
* Fail closed: an unknown, malformed, foreign (other archive), pre-activation or ahead-of-head cursor, and one whose
  seq now holds a different event (or none), is an error.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
from dataclasses import dataclass, replace
from typing import Any

from agentch import people, queries
from agentch.db import read_snapshot, transaction
from agentch.textutil import UNTRUSTED_CONTENT_NOTICE, clean_text
from agentch.timeutil import iso_from_ms

# Deliberately not "agentch_": agentch.auth.authenticate refuses anything without that prefix before any lookup,
# so a feed credential can never be mistaken for an ingest/read/admin token, and vice versa.
FEED_TOKEN_PREFIX = "agentchfeed_"
_MAX_TOKEN_LENGTH = 200
MAX_CREDENTIAL_NAME_CHARS = 64

# "tfc2_" + 32 hex + "_<seq>" + "_" + 32 hex + four "_<up to 18 digits>" groups fits in 165 characters.
MAX_CURSOR_LENGTH = 180
_CURSOR = re.compile(
    r"^tfc2_([0-9a-f]{32})_(\d{1,18})_(0|[0-9a-f]{32})(?:_(\d{1,18})_(\d{1,18})(?:_(\d{1,18})_(\d{1,18}))?)?$"
)
_SOURCE_ID = re.compile(r"^tfe_[0-9a-f]{32}$")
SOURCE_ID_LENGTH = 36
MAX_VALIDITY_SOURCES = 50
# Comma-separated source ids of one validity request: 50 ids and 49 commas.
MAX_VALIDITY_QUERY_LENGTH = MAX_VALIDITY_SOURCES * (SOURCE_ID_LENGTH + 1) - 1

MAX_PAGE_ITEMS = 20
DEFAULT_PAGE_ITEMS = 10
# At least one code point (at most 4 UTF-8 bytes) always fits an empty page, so a text continuation always advances.
MIN_PAGE_TEXT_BYTES = 4_096
DEFAULT_PAGE_TEXT_BYTES = 65_536
MAX_PAGE_TEXT_BYTES = 262_144
MAX_PAGE_SEGMENTS = 500

STATE_AVAILABLE = "available"
STATE_ERASED = "erased"  # recording-wide transcript erasure: no text is ever served again
STATE_UNAVAILABLE = "unavailable"  # recording row missing or no longer 'transcribed'
# Validity only: not an event of this archive, or one completed at or before this credential's activation.
STATE_UNKNOWN = "unknown"


class FeedError(Exception):
    """A refused feed request; the API maps it to an HTTP error with this status and code."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class FeedCredentialError(ValueError):
    """A feed credential cannot be created or rotated as requested (CLI only)."""


@dataclass(frozen=True)
class FeedPrincipal:
    credential_id: str
    name: str
    # Feed head when the credential's rotation chain was activated; the reader may never ask for anything before it.
    baseline_seq: int


@dataclass(frozen=True)
class TextProgress:
    """Of the segment named by FeedPosition.after: its first ``chars`` code points at ``revision`` were delivered."""

    chars: int
    revision: int  # segment_revisions.version of the delivered text, 0 = machine text never revised


@dataclass(frozen=True)
class FeedPosition:
    """Everything up to event ``seq`` was delivered; with ``after`` only up to that (start_ms, segment_id) of it.

    ``event`` is the 32 hex of the event_id at ``seq`` (None only for seq 0, before the first event). With
    ``within`` as well, the segment at ``after`` was delivered only partly (a text continuation).
    """

    seq: int
    event: str | None
    after: tuple[int, int] | None = None
    within: TextProgress | None = None


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _new_secret() -> tuple[str, str]:
    return FEED_TOKEN_PREFIX + secrets.token_urlsafe(32), "tfk_" + secrets.token_hex(16)


def create_credential(conn: sqlite3.Connection, *, name: str, now_ms: int) -> tuple[str, str, int]:
    """Creates the single active feed credential; returns (credential_id, plaintext token, baseline_seq).

    The plaintext is not stored anywhere. Refuses while another credential is active (one personal assistant);
    to replace an active credential without losing the reader's position, use rotate_credential.
    """
    cleaned = clean_text(name)
    if not cleaned or len(cleaned) > MAX_CREDENTIAL_NAME_CHARS:
        raise FeedCredentialError(f"feed credential name must be 1-{MAX_CREDENTIAL_NAME_CHARS} visible characters")
    token, credential_id = _new_secret()
    with transaction(conn):  # BEGIN IMMEDIATE: the active check, the head and the insert see one state
        active = conn.execute(
            "SELECT credential_id FROM transcript_feed_credentials WHERE revoked_at_ms IS NULL"
        ).fetchone()
        if active is not None:
            raise FeedCredentialError(
                f"feed credential {active['credential_id']} is still active; rotate it, or revoke it before creating "
                "another"
            )
        baseline = _head_seq(conn)
        conn.execute(
            """INSERT INTO transcript_feed_credentials (credential_id, name, token_sha256, baseline_seq, created_at_ms)
               VALUES (?, ?, ?, ?, ?)""",
            (credential_id, cleaned, _hash(token), baseline, now_ms),
        )
    return credential_id, token, baseline


def rotate_credential(conn: sqlite3.Connection, credential_id: str, *, now_ms: int) -> tuple[str, str, int]:
    """Replaces the active credential with a new secret that keeps its activation baseline.

    Revokes ``credential_id`` and creates its successor in one transaction, so there is no moment without a
    credential and the successor's activation cursor equals the predecessor's. The reader keeps its saved cursor:
    every event after it, including events completed while the old secret was in use and not yet read, is still
    delivered. Returns (new credential_id, plaintext token, baseline_seq).
    """
    token, new_id = _new_secret()
    with transaction(conn):
        current = conn.execute(
            """SELECT name, baseline_seq FROM transcript_feed_credentials
               WHERE credential_id = ? AND revoked_at_ms IS NULL""",
            (credential_id,),
        ).fetchone()
        if current is None:
            raise FeedCredentialError(f"feed credential {credential_id} is not active; nothing to rotate")
        conn.execute(
            "UPDATE transcript_feed_credentials SET revoked_at_ms = ? WHERE credential_id = ?", (now_ms, credential_id)
        )
        conn.execute(
            """INSERT INTO transcript_feed_credentials
                   (credential_id, name, token_sha256, baseline_seq, created_at_ms, rotated_from_credential_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (new_id, current["name"], _hash(token), current["baseline_seq"], now_ms, credential_id),
        )
    return new_id, token, current["baseline_seq"]


def revoke_credential(conn: sqlite3.Connection, credential_id: str, now_ms: int) -> bool:
    with transaction(conn):
        cursor = conn.execute(
            "UPDATE transcript_feed_credentials SET revoked_at_ms = ? WHERE credential_id = ? AND revoked_at_ms IS NULL",
            (now_ms, credential_id),
        )
    return cursor.rowcount == 1


def list_credentials(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Never returns the digest."""
    return conn.execute(
        """SELECT credential_id, name, baseline_seq, created_at_ms, revoked_at_ms, rotated_from_credential_id
           FROM transcript_feed_credentials ORDER BY id"""
    ).fetchall()


def authenticate(conn: sqlite3.Connection, presented_token: str) -> FeedPrincipal | None:
    if not presented_token.startswith(FEED_TOKEN_PREFIX) or len(presented_token) > _MAX_TOKEN_LENGTH:
        return None
    row = conn.execute(
        """SELECT credential_id, name, baseline_seq FROM transcript_feed_credentials
           WHERE token_sha256 = ? AND revoked_at_ms IS NULL""",
        (_hash(presented_token),),
    ).fetchone()
    if row is None:
        return None
    return FeedPrincipal(credential_id=row["credential_id"], name=row["name"], baseline_seq=row["baseline_seq"])


def _feed_hex(conn: sqlite3.Connection) -> str:
    row = conn.execute("SELECT feed_id FROM transcript_feed_meta WHERE singleton = 1").fetchone()
    if row is None:
        # init_db always creates it; a missing row means a damaged or foreign database, so refuse.
        raise FeedError(503, "feed_not_initialized", "The transcript feed of this archive is not initialized.")
    return row["feed_id"].removeprefix("tff_")


def _head_seq(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COALESCE(MAX(seq), 0) AS head FROM transcript_feed_events").fetchone()["head"]


_BEFORE_FIRST_EVENT = FeedPosition(seq=0, event=None)


def _event_hex(event_id: str) -> str:
    return event_id.removeprefix("tfe_")


def _done(seq: int, event_id: str) -> FeedPosition:
    return FeedPosition(seq=seq, event=_event_hex(event_id))


def _head_position(conn: sqlite3.Connection) -> FeedPosition:
    row = conn.execute("SELECT seq, event_id FROM transcript_feed_events ORDER BY seq DESC LIMIT 1").fetchone()
    return _BEFORE_FIRST_EVENT if row is None else _done(row["seq"], row["event_id"])


def _activation_position(conn: sqlite3.Connection, principal: FeedPrincipal) -> FeedPosition:
    """The done-position at the credential's baseline_seq (the head when its rotation chain was activated)."""
    if principal.baseline_seq == 0:
        return _BEFORE_FIRST_EVENT
    row = conn.execute(
        "SELECT event_id FROM transcript_feed_events WHERE seq = ?", (principal.baseline_seq,)
    ).fetchone()
    if row is None:
        # The insert guard pins baseline_seq to an existing head and events are never deleted, so the credential
        # table and the events no longer belong together (a damaged or partly replaced archive).
        raise FeedError(
            503, "feed_inconsistent",
            "The feed event at this credential's activation is missing; create a new feed credential.",
        )
    return _done(principal.baseline_seq, row["event_id"])


def _previous_position(conn: sqlite3.Connection, seq: int) -> FeedPosition:
    """The done-position of the event before ``seq``: reading from it delivers event ``seq`` again from its start."""
    row = conn.execute(
        "SELECT seq, event_id FROM transcript_feed_events WHERE seq < ? ORDER BY seq DESC LIMIT 1", (seq,)
    ).fetchone()
    return _BEFORE_FIRST_EVENT if row is None else _done(row["seq"], row["event_id"])


def _verify_cursor_event(conn: sqlite3.Connection, position: FeedPosition) -> None:
    """Refuses a cursor whose seq does not hold the event it was issued for (restored or replaced archive)."""
    if position.seq == 0:
        return
    row = conn.execute("SELECT event_id FROM transcript_feed_events WHERE seq = ?", (position.seq,)).fetchone()
    if row is None or _event_hex(row["event_id"]) != position.event:
        raise FeedError(
            409, "cursor_event_mismatch",
            "This cursor names an event this archive does not have at that position; the archive was restored or "
            "replaced. Bootstrap again from the head endpoint.",
        )


def encode_cursor(feed_hex: str, position: FeedPosition) -> str:
    cursor = f"tfc2_{feed_hex}_{position.seq}_{position.event or '0'}"
    if position.after is not None:
        cursor += f"_{position.after[0]}_{position.after[1]}"
        if position.within is not None:
            cursor += f"_{position.within.chars}_{position.within.revision}"
    return cursor


def decode_cursor(raw: str, feed_hex: str) -> FeedPosition:
    """Parses a cursor of this archive. Its event is checked against the archive by _verify_cursor_event."""
    match = _CURSOR.match(raw) if len(raw) <= MAX_CURSOR_LENGTH else None
    invalid = FeedError(422, "invalid_cursor", "cursor must be a cursor returned by this feed")
    if match is None:
        raise invalid
    seq, event = int(match.group(2)), match.group(3)
    # Never issued: seq 0 with an event id or a position inside it, an event without its id, or a continuation
    # that delivered no code point.
    if (seq == 0) != (event == "0") or (seq == 0 and match.group(4) is not None) or (
        match.group(6) is not None and int(match.group(6)) == 0
    ):
        raise invalid
    if match.group(1) != feed_hex:
        raise FeedError(
            409, "cursor_feed_mismatch",
            "This cursor belongs to another archive; bootstrap again from the head endpoint.",
        )
    position = FeedPosition(seq=seq, event=None if seq == 0 else event)
    if match.group(4) is None:
        return position
    after = (int(match.group(4)), int(match.group(5)))
    if match.group(6) is None:
        return replace(position, after=after)
    return replace(position, after=after, within=TextProgress(int(match.group(6)), int(match.group(7))))


def read_head(conn: sqlite3.Connection, principal: FeedPrincipal) -> dict[str, Any]:
    """Bootstrap: cursors only, no recording ids and no text."""
    with read_snapshot(conn):
        feed_hex = _feed_hex(conn)
        head = _head_position(conn)
        activation = _activation_position(conn, principal)
    return {
        "feed_id": f"tff_{feed_hex}",
        # Start the first read here: it is the head when this credential (or the first credential it was rotated
        # from) was activated, so nothing completed before activation is delivered and nothing since is skipped.
        "activation_cursor": encode_cursor(feed_hex, activation),
        "head_cursor": encode_cursor(feed_hex, head),
        "events_since_activation": head.seq - principal.baseline_seq,
    }


def read_validity(conn: sqlite3.Connection, principal: FeedPrincipal, source_ids: list[str]) -> dict[str, Any]:
    """The current version and state of each stored source id, in request order; never any text or private field.

    A source is one feed event (the ``source_id`` of an item). Only events after this credential's activation are
    reported; anything else, including an id this archive never issued, is ``unknown``. ``source_version`` is
    set only while the source is ``available``. A reader compares it with the version it stored next to its
    summary and treats any difference, and every state other than ``available``, as "the summary is stale".
    """
    if not 1 <= len(source_ids) <= MAX_VALIDITY_SOURCES:
        raise FeedError(
            422, "invalid_source_count", f"send between 1 and {MAX_VALIDITY_SOURCES} source ids per request"
        )
    if any(_SOURCE_ID.match(source_id) is None for source_id in source_ids):
        raise FeedError(422, "invalid_source_id", "source ids must be source_id values returned by this feed")
    results: list[dict[str, Any]] = []
    with read_snapshot(conn):
        feed_hex = _feed_hex(conn)
        for source_id in source_ids:
            # Deliberately not queries.get_recording or any segment query: this path reads no text.
            row = conn.execute(
                """SELECT e.seq, v.version_id, r.status AS recording_status,
                          (te.recording_id IS NOT NULL) AS erased
                   FROM transcript_feed_events AS e
                   LEFT JOIN transcript_feed_source_versions AS v ON v.recording_id = e.recording_id
                   LEFT JOIN recordings AS r ON r.id = e.recording_id
                   LEFT JOIN transcript_erasures AS te ON te.recording_id = e.recording_id
                   WHERE e.event_id = ?""",
                (source_id,),
            ).fetchone()
            results.append({"source_id": source_id, **_validity(row, principal)})
    return {"feed_id": f"tff_{feed_hex}", "sources": results}


def _validity(row: sqlite3.Row | None, principal: FeedPrincipal) -> dict[str, Any]:
    if row is None or row["seq"] <= principal.baseline_seq:
        return {"state": STATE_UNKNOWN, "source_version": None}
    if row["erased"]:
        return {"state": STATE_ERASED, "source_version": None}
    if row["recording_status"] != "transcribed" or row["version_id"] is None:
        return {"state": STATE_UNAVAILABLE, "source_version": None}
    return {"state": STATE_AVAILABLE, "source_version": row["version_id"]}


@dataclass(frozen=True)
class _BuiltItem:
    view: dict[str, Any]
    complete: bool
    position: FeedPosition
    text_bytes: int
    segment_count: int


def read_page(
    conn: sqlite3.Connection,
    principal: FeedPrincipal,
    *,
    cursor: str,
    limit: int = DEFAULT_PAGE_ITEMS,
    max_text_bytes: int = DEFAULT_PAGE_TEXT_BYTES,
) -> dict[str, Any]:
    """The transcripts completed after ``cursor``, oldest completion first, within the page limits.

    The caller stores ``next_cursor`` as its checkpoint only after it has processed the page; while
    ``has_more`` is true it reads again from ``next_cursor``. Nothing is written by a read.
    """
    if not 1 <= limit <= MAX_PAGE_ITEMS:
        raise FeedError(422, "invalid_limit", f"limit must be between 1 and {MAX_PAGE_ITEMS}")
    if not MIN_PAGE_TEXT_BYTES <= max_text_bytes <= MAX_PAGE_TEXT_BYTES:
        raise FeedError(
            422, "invalid_max_text_bytes",
            f"max_text_bytes must be between {MIN_PAGE_TEXT_BYTES} and {MAX_PAGE_TEXT_BYTES}",
        )
    with read_snapshot(conn):
        feed_hex = _feed_hex(conn)
        start = decode_cursor(cursor, feed_hex)
        head = _head_position(conn)
        # The exact activation event is also historical: only its completed position is a valid start.
        # A continuation would revisit that event rather than starting after it.
        if start.seq < principal.baseline_seq or (start.seq == principal.baseline_seq and start.after is not None):
            raise FeedError(
                410, "cursor_before_activation",
                "This cursor is older than the activation of this credential; start from activation_cursor.",
            )
        if start.seq > head.seq:
            # Events are never deleted, so this archive was replaced by an older copy (restore or migration).
            raise FeedError(
                409, "cursor_ahead_of_feed",
                "This cursor is ahead of the feed head; the archive was restored or replaced. Bootstrap again.",
            )
        # Numeric order drives the walk, but the seq must still hold the event the cursor was issued for.
        _verify_cursor_event(conn, start)
        first_seq = start.seq if start.after is not None else start.seq + 1
        events = conn.execute(
            """SELECT seq, recording_id, completed_at_ms, event_id FROM transcript_feed_events
               WHERE seq >= ? ORDER BY seq LIMIT ?""",
            (first_seq, limit + 1),
        ).fetchall()

        items: list[dict[str, Any]] = []
        position = start
        text_bytes = 0
        segments_left = MAX_PAGE_SEGMENTS
        stopped = False
        for event in events:
            if len(items) == limit:
                stopped = True
                break
            resume = start if event["seq"] == start.seq and start.after is not None else None
            built = _build_item(
                conn, feed_hex, event,
                resume=resume,
                bytes_left=max_text_bytes - text_bytes,
                segments_left=segments_left,
                first_in_page=not items,
            )
            if built is None:
                stopped = True
                break
            items.append(built.view)
            position = built.position
            text_bytes += built.text_bytes
            segments_left -= built.segment_count
            if not built.complete:
                stopped = True
                break
    return {
        "content_notice": UNTRUSTED_CONTENT_NOTICE,
        "feed_id": f"tff_{feed_hex}",
        "cursor": encode_cursor(feed_hex, start),
        "items": items,
        "next_cursor": encode_cursor(feed_hex, position),
        "has_more": stopped,
        "head_cursor": encode_cursor(feed_hex, head),
        "page": {
            "limit": limit, "max_text_bytes": max_text_bytes, "max_segments": MAX_PAGE_SEGMENTS,
            "text_bytes": text_bytes,
        },
    }


def _build_item(
    conn: sqlite3.Connection,
    feed_hex: str,
    event: sqlite3.Row,
    *,
    resume: FeedPosition | None,
    bytes_left: int,
    segments_left: int,
    first_in_page: bool,
) -> _BuiltItem | None:
    """One recording (or the next part of it). None when nothing of it fits the rest of this page."""
    recording = queries.get_recording(conn, event["recording_id"])
    view: dict[str, Any] = {
        "event_seq": event["seq"],
        # Stable source identity (the random event id): key stored summaries on it and revalidate with it.
        "source_id": event["event_id"],
        # Re-reading from here delivers this recording again from its start (with whatever completed after it).
        "replay_cursor": encode_cursor(feed_hex, _previous_position(conn, event["seq"])),
        "recording_id": event["recording_id"],
        # Server time the transcript was finalized (recordings.transcribed_at_ms at completion); may be null.
        "completed_at": iso_from_ms(event["completed_at_ms"]),
        "continued": resume is not None,
        "recording": _recording_view(conn, recording) if recording is not None else None,
    }
    done = _done(event["seq"], event["event_id"])
    if recording is None or recording["status"] != "transcribed" or recording["transcript_erasure_id"] is not None:
        state = STATE_UNAVAILABLE if recording is None or recording["status"] != "transcribed" else STATE_ERASED
        view.update(state=state, source_version=None, complete=True, segments=[],
                    position=encode_cursor(feed_hex, done))
        return _BuiltItem(view=view, complete=True, position=done, text_bytes=0, segment_count=0)
    # Read in the same snapshot as the text below, so it is the version of exactly what this item delivers.
    version = conn.execute(
        "SELECT version_id FROM transcript_feed_source_versions WHERE recording_id = ?", (event["recording_id"],)
    ).fetchone()
    view["source_version"] = version["version_id"] if version is not None else None

    key = resume.after if resume is not None else None
    progress = resume.within if resume is not None else None
    rows = queries.list_feed_segments(
        conn, event["recording_id"], key=key, include_key=progress is not None, limit=segments_left + 1,
    )
    # The segment a text continuation resumes in, when it still exists. When it was erased since, the first row is
    # a later segment: nothing more of the erased one exists, so the read simply continues after it.
    resumed_id: int | None = None
    first_offset, restarted = 0, False
    if progress is not None and key is not None and rows and rows[0]["segment_id"] == key[1]:
        resumed_id = key[1]
        first_offset, restarted = _resume_offset(rows[0], progress)

    segments: list[dict[str, Any]] = []
    used = 0
    position = resume if resume is not None else done
    split = False
    for index, row in enumerate(rows[:segments_left]):
        resumed_here = index == 0 and row["segment_id"] == resumed_id
        offset = first_offset if resumed_here else 0
        remainder = row["text"][offset:]
        size = len(remainder.encode("utf-8"))
        row_key = (row["start_ms"], row["segment_id"])
        if used + size <= bytes_left:
            segments.append(_segment_view(row, part=remainder, offset=offset, final=True,
                                          restarted=restarted and resumed_here))
            used += size
            position = replace(done, after=row_key)
            continue
        if not (first_in_page and not segments):
            break  # earlier text fills this page; the segment starts the next page whole (or split there)
        part = _utf8_prefix(remainder, bytes_left)
        if not part:
            # Unreachable while MIN_PAGE_TEXT_BYTES >= 4; refuse instead of advancing past undelivered text.
            raise FeedError(
                500, "segment_text_not_deliverable",
                "The next segment text cannot be delivered within this page; the cursor was not advanced.",
            )
        segments.append(_segment_view(row, part=part, offset=offset, final=False,
                                      restarted=restarted and resumed_here))
        used += len(part.encode("utf-8"))
        position = replace(
            done, after=row_key,
            within=TextProgress(chars=offset + len(part), revision=row["revision_version"] or 0),
        )
        split = True
        break
    complete = not split and len(segments) == len(rows)
    if not complete and not segments:
        return None
    if complete:
        position = done
    view.update(
        state=STATE_AVAILABLE, complete=complete, segments=segments, position=encode_cursor(feed_hex, position)
    )
    return _BuiltItem(view=view, complete=complete, position=position, text_bytes=used, segment_count=len(segments))


def _resume_offset(row: sqlite3.Row, progress: TextProgress) -> tuple[int, bool]:
    """Where to continue a partly delivered segment: (code point offset, restarted).

    The same revision continues at the delivered offset. A correction or clear in between changed the text, so
    the offset means nothing for the new text: the segment restarts at 0 and the part says so (the reader drops
    the parts it got before). A same-revision offset beyond the text was never issued by this feed and fails.
    """
    if (row["revision_version"] or 0) != progress.revision:
        return 0, True
    if progress.chars >= len(row["text"]):
        raise FeedError(409, "cursor_unknown_position", "This cursor names a text position that does not exist.")
    return progress.chars, False


def _utf8_prefix(text: str, max_bytes: int) -> str:
    """The longest prefix of whole code points whose UTF-8 encoding fits max_bytes."""
    # Cutting the encoding can only leave an incomplete sequence at the very end; dropping it keeps whole code points.
    return text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")


def _recording_view(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    """Curated stored facts of one recording (queries.get_recording), shaped by the read API's clock views.

    Excluded on purpose: file name, content hash, byte size, client model, raw client timestamps, audio retention
    and file details, admin notes and correction reasons. The archive stores no language, so none is reported.
    """
    from agentch.api import views  # deferred: agentch.api pulls in the HTTP application, the CLI imports this module

    speakers = queries.list_feed_speakers(conn, row["id"])
    self_label = next((s["label"] for s in speakers if s["is_self"]), None)
    return {
        # Ingest path stored at intake: 'auday' (device upload or import) or 'manual'.
        "source": row["source"],
        "status": row["status"],
        # Server receipt time. Never a stand-in for the recording time.
        "received_at": iso_from_ms(row["received_at_ms"]),
        # Server time the transcript was (last) finalized.
        "transcribed_at": iso_from_ms(row["transcribed_at_ms"]),
        "duration_ms": row["duration_ms"],
        "speech_ms": row["speech_ms"],
        # device_recorded_at / auday_native_filename_utc / admin_clock_correction / unknown.
        "time_basis": views.time_basis(row),
        # Effective start/end, their basis and trust; start and end are null when the recording time is unknown.
        "recording_time": views.recording_time_view(row),
        "clock_revision": row["clock_revision"],
        "diarization_status": row["diarization_status"],
        "transcription": {"provider": row["transcription_provider"], "model": row["transcription_model"]},
        "segment_count": row["segment_count"],
        "transcript_erasure": {
            "erased": row["transcript_erasure_id"] is not None,
            "erased_at": iso_from_ms(row["transcript_erased_at_ms"]),
        },
        "segments_erased_individually": row["segments_erased_individually"],
        "speakers": [
            {
                **views.speaker_row_view(s, self_label),
                "confirmed_person": people.read_view(s["confirmed_person_id"], s["confirmed_person_name"]),
            }
            for s in speakers
        ],
    }


def _segment_view(row: sqlite3.Row, *, part: str, offset: int, final: bool, restarted: bool) -> dict[str, Any]:
    """One segment (or one text part of it), shaped by the read API's views. The text is the current text."""
    from agentch.api import views  # deferred, see _recording_view

    return {
        "segment_id": row["segment_id"],
        "chunk_index": row["chunk_index"],
        # Offsets on the original recording timeline; stable for the life of the segment.
        "start_ms": row["start_ms"],
        "end_ms": row["end_ms"],
        # spoken_at / spoken_within: absolute chunk window (precision "chunk"), null when the recording time is unknown.
        "speech_time": views.speech_time_view(row),
        # The recording-local slot ('A'..'Z' or unknown) with its admin-set name; never inferred.
        "speaker": views.speaker_view(
            row["speaker_label"], row["speaker_display_name"], row["speaker_id"],
            views.speaker_relation(row["speaker_label"], row["speaker_is_self"], row["self_label"]),
        ),
        # The admin-confirmed person of exactly this slot, or null.
        "confirmed_person": people.read_view(row["confirmed_person_id"], row["confirmed_person_name"]),
        # Anonymous chunk-local provider speaker hint, or null; never an identity.
        "chunk_speaker": views.chunk_speaker_view(row),
        # machine_transcript or human_correction, with the latest revision event version.
        "transcript": views.transcript_view(row),
        "text": part,
        "text_bytes": len(part.encode("utf-8")),
        # Code point offset of this part in the segment's current text, and that text's length in code points.
        "text_offset": offset,
        "text_total_chars": len(row["text"]),
        "text_final": final,
        # True when the text changed after earlier parts were delivered; drop those parts, this restarts at 0.
        "text_restarted": restarted,
    }
