"""Confirmed people: an admin-curated registry and explicit slot-to-person links (schema 17, Issue #66).

A person is created only by an admin and has one display name plus optional private attributes. A
recording-local speaker slot (recording_speakers) refers to a person only after an admin links that exact
slot (recording, label and the slot's current speaker_id) to the person. Nothing here infers a link: equal
chunk-local ordinals, equal slot display names, first-person wording and audio are never used, and no voice
embedding is computed or stored. A later automatic matcher would have to propose links for a human to
confirm through the same link operation.

Read scope sees only {person_id, display_name}. Attributes, link provenance and revisions are admin-only.

Every function that writes must run inside db.transaction() (BEGIN IMMEDIATE), so concurrent admin writes
are serialized; the unique normalized name and the optimistic revision / expected link turn a lost race
into a 409 instead of a duplicate or a silent overwrite.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Any

from agentch.textutil import clean_text, normalize_for_search
from agentch.timeutil import iso_from_ms

PERSON_ID_PATTERN = r"^per_[0-9a-f]{32}$"
MAX_NAME_CHARS = 64
MAX_ATTRIBUTES = 8
ATTRIBUTE_KEY_PATTERN = r"^[a-z][a-z0-9_]{0,31}$"
MAX_ATTRIBUTE_VALUE_CHARS = 200
MAX_PAGE = 100
# Links listed in one admin person view; link_count always reports the total.
MAX_LINKS_IN_VIEW = 100
KIND = "confirmed_person"

_ATTRIBUTE_KEY = re.compile(ATTRIBUTE_KEY_PATTERN)


class PersonError(Exception):
    """A refused person or link operation; status/code/message map directly to the API error."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Outcome:
    changed: bool


def new_person_id() -> str:
    return f"per_{uuid.uuid4().hex}"


def clean_name(value: str) -> tuple[str, str]:
    """Returns (display_name, normalized) or raises 422 when nothing visible remains."""
    name = clean_text(value)
    if not name or len(name) > MAX_NAME_CHARS:
        raise PersonError(422, "invalid_display_name",
                          f"display_name must contain 1 to {MAX_NAME_CHARS} visible characters")
    return name, normalize_for_search(name)


def clean_attributes(value: dict[str, str] | None) -> str | None:
    """Validates and serializes private attributes. None or {} stores NULL (no attributes)."""
    if not value:
        return None
    if len(value) > MAX_ATTRIBUTES:
        raise PersonError(422, "invalid_attributes", f"at most {MAX_ATTRIBUTES} attributes are allowed")
    cleaned: dict[str, str] = {}
    for key, raw in value.items():
        if not isinstance(key, str) or not _ATTRIBUTE_KEY.match(key):
            raise PersonError(422, "invalid_attributes",
                              "attribute keys must be 1-32 characters of a-z, 0-9 or _, starting with a letter")
        if not isinstance(raw, str):
            raise PersonError(422, "invalid_attributes", "attribute values must be strings")
        text = clean_text(raw)
        if not text or len(text) > MAX_ATTRIBUTE_VALUE_CHARS:
            raise PersonError(422, "invalid_attributes",
                              f"attribute values must contain 1 to {MAX_ATTRIBUTE_VALUE_CHARS} visible characters")
        cleaned[key] = text
    return json.dumps(cleaned, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def get(conn: sqlite3.Connection, person_id: str) -> sqlite3.Row | None:
    return conn.execute(
        """SELECT person_id, display_name, attributes_json, revision, created_at_ms, updated_at_ms
           FROM people WHERE person_id = ?""",
        (person_id,),
    ).fetchone()


def require(conn: sqlite3.Connection, person_id: str) -> sqlite3.Row:
    row = get(conn, person_id)
    if row is None:
        raise PersonError(404, "person_not_found", "No confirmed person with this id.")
    return row


def _name_taken(conn: sqlite3.Connection, name_norm: str, except_person_id: str | None) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT person_id FROM people WHERE display_name_norm = ? AND person_id IS NOT ?", (name_norm, except_person_id)
    ).fetchone()


def _refuse_taken_name(conn: sqlite3.Connection, name_norm: str, except_person_id: str | None) -> None:
    taken = _name_taken(conn, name_norm, except_person_id)
    if taken is not None:
        raise PersonError(
            409, "person_name_taken",
            f"Person {taken['person_id']} already has this display name. Reuse that person, or choose a name that "
            "tells the two people apart.",
        )


def create(
    conn: sqlite3.Connection, *, display_name: str, attributes: dict[str, str] | None, now_ms: int,
    token_id: int | None,
) -> sqlite3.Row:
    """Registers one person. A second person with the same normalized name is 409 (a retry after a lost
    response also lands here and the message names the existing id)."""
    name, name_norm = clean_name(display_name)
    attributes_json = clean_attributes(attributes)
    _refuse_taken_name(conn, name_norm, None)
    person_id = new_person_id()
    conn.execute(
        """INSERT INTO people (person_id, display_name, display_name_norm, attributes_json, revision,
               created_at_ms, updated_at_ms, created_by_token_id) VALUES (?, ?, ?, ?, 1, ?, ?, ?)""",
        (person_id, name, name_norm, attributes_json, now_ms, now_ms, token_id),
    )
    return require(conn, person_id)


_UNSET: Any = object()


def update(
    conn: sqlite3.Connection, person_id: str, *, expected_revision: int, display_name: str | None = _UNSET,
    attributes: dict[str, str] | None = _UNSET, now_ms: int,
) -> tuple[sqlite3.Row, Outcome]:
    """Renames and/or replaces the attributes of one person. Omitted fields keep their value; attributes
    null or {} clears them. A request equal to the stored values changes nothing (changed false)."""
    row = require(conn, person_id)
    if row["revision"] != expected_revision:
        raise PersonError(409, "revision_conflict",
                          f"The person is at revision {row['revision']}, not {expected_revision}; read it again.")
    name, name_norm = row["display_name"], normalize_for_search(row["display_name"])
    if display_name is not _UNSET:
        if display_name is None:
            raise PersonError(422, "invalid_display_name", "display_name cannot be null; a person always has a name")
        name, name_norm = clean_name(display_name)
        _refuse_taken_name(conn, name_norm, person_id)
    attributes_json = row["attributes_json"] if attributes is _UNSET else clean_attributes(attributes)
    if name == row["display_name"] and attributes_json == row["attributes_json"]:
        return row, Outcome(changed=False)
    conn.execute(
        """UPDATE people SET display_name = ?, display_name_norm = ?, attributes_json = ?, revision = revision + 1,
               updated_at_ms = ? WHERE person_id = ?""",
        (name, name_norm, attributes_json, now_ms, person_id),
    )
    return require(conn, person_id), Outcome(changed=True)


def delete(conn: sqlite3.Connection, person_id: str, *, expected_revision: int) -> int:
    """Deletes the person, its private attributes and every link to it; returns the number of links removed.

    Slots, their labels and their slot display names stay: they were never derived from the person.
    The id is random and is never issued again, so a stale reference only ever resolves to 404.
    """
    row = require(conn, person_id)
    if row["revision"] != expected_revision:
        raise PersonError(409, "revision_conflict",
                          f"The person is at revision {row['revision']}, not {expected_revision}; read it again.")
    # Schema 18: voice reference intents of this person go with it (explicit; ON DELETE CASCADE is a backstop).
    conn.execute("DELETE FROM voice_reference_intents WHERE person_id = ?", (person_id,))
    links = conn.execute("DELETE FROM recording_speaker_people WHERE person_id = ?", (person_id,)).rowcount
    conn.execute("DELETE FROM people WHERE person_id = ?", (person_id,))
    return links


def list_people(conn: sqlite3.Connection, *, limit: int, offset: int) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT person_id, display_name, attributes_json, revision, created_at_ms, updated_at_ms,
                  (SELECT COUNT(*) FROM recording_speaker_people AS l WHERE l.person_id = p.person_id) AS link_count
           FROM people AS p ORDER BY display_name_norm, person_id LIMIT ? OFFSET ?""",
        (limit, offset),
    ).fetchall()


def current_link(conn: sqlite3.Connection, recording_id: str, label: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT person_id, speaker_id, linked_at_ms FROM recording_speaker_people WHERE recording_id = ? AND label = ?",
        (recording_id, label),
    ).fetchone()


def _require_slot(conn: sqlite3.Connection, recording_id: str, label: str, speaker_id: str) -> None:
    if conn.execute("SELECT 1 FROM recordings WHERE id = ?", (recording_id,)).fetchone() is None:
        raise PersonError(404, "recording_not_found", "No recording with this id.")
    slot = conn.execute(
        "SELECT speaker_id FROM recording_speakers WHERE recording_id = ? AND label = ?", (recording_id, label)
    ).fetchone()
    if slot is None:
        raise PersonError(404, "speaker_not_found", "This recording has no speaker with that label.")
    if slot["speaker_id"] != speaker_id:
        raise PersonError(
            409, "speaker_slot_mismatch",
            "speaker_id does not match this recording's slot with that label; read the recording's speakers again.",
        )


def _refuse_unexpected(current: str | None, expected: str | None) -> None:
    if current != expected:
        raise PersonError(
            409, "person_link_conflict",
            f"The slot is linked to {current or 'no person'}, not {expected or 'no person'}; read it again.",
        )


def link(
    conn: sqlite3.Connection, recording_id: str, label: str, *, speaker_id: str, person_id: str,
    expected_person_id: str | None, now_ms: int, token_id: int | None,
) -> Outcome:
    """Links one exact slot to one person, or corrects an existing link (expected_person_id = current link).

    Replaying a successful request is changed false. The slot's own display_name is not touched.
    """
    _require_slot(conn, recording_id, label, speaker_id)
    require(conn, person_id)
    existing = current_link(conn, recording_id, label)
    current = existing["person_id"] if existing is not None else None
    if current == person_id:
        return Outcome(changed=False)
    _refuse_unexpected(current, expected_person_id)
    other = conn.execute(
        "SELECT label FROM recording_speaker_people WHERE recording_id = ? AND person_id = ?", (recording_id, person_id)
    ).fetchone()
    if other is not None:
        raise PersonError(
            409, "person_already_linked_in_recording",
            f"This person is already linked to speaker {other['label']} of this recording. Unlink that slot, or "
            "reassign its segments to one slot first.",
        )
    if existing is not None:
        conn.execute("DELETE FROM recording_speaker_people WHERE recording_id = ? AND label = ?", (recording_id, label))
    conn.execute(
        """INSERT INTO recording_speaker_people (recording_id, label, speaker_id, person_id, linked_at_ms,
               linked_by_token_id) VALUES (?, ?, ?, ?, ?, ?)""",
        (recording_id, label, speaker_id, person_id, now_ms, token_id),
    )
    return Outcome(changed=True)


def unlink(
    conn: sqlite3.Connection, recording_id: str, label: str, *, speaker_id: str, expected_person_id: str,
) -> Outcome:
    """Removes the slot's link. Already unlinked is changed false; a different current link is 409."""
    _require_slot(conn, recording_id, label, speaker_id)
    existing = current_link(conn, recording_id, label)
    if existing is None:
        return Outcome(changed=False)
    _refuse_unexpected(existing["person_id"], expected_person_id)
    conn.execute("DELETE FROM recording_speaker_people WHERE recording_id = ? AND label = ?", (recording_id, label))
    return Outcome(changed=True)


def read_view(person_id: str | None, display_name: str | None) -> dict[str, Any] | None:
    """The only shape read scope and MCP ever see: no attributes, revision or link provenance."""
    if person_id is None:
        return None
    return {"kind": KIND, "person_id": person_id, "display_name": display_name}


def admin_view(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    person_id = row["person_id"]
    link_count = conn.execute(
        "SELECT COUNT(*) FROM recording_speaker_people WHERE person_id = ?", (person_id,)
    ).fetchone()[0]
    links = conn.execute(
        """SELECT recording_id, label, speaker_id, linked_at_ms FROM recording_speaker_people WHERE person_id = ?
           ORDER BY linked_at_ms DESC, recording_id, label LIMIT ?""",
        (person_id, MAX_LINKS_IN_VIEW),
    ).fetchall()
    return {
        "kind": KIND,
        "person_id": person_id,
        "display_name": row["display_name"],
        "attributes": json.loads(row["attributes_json"]) if row["attributes_json"] else {},
        "revision": row["revision"],
        "created_at": iso_from_ms(row["created_at_ms"]),
        "updated_at": iso_from_ms(row["updated_at_ms"]),
        "link_count": link_count,
        "links": [
            {"recording_id": link_row["recording_id"], "label": link_row["label"],
             "speaker_id": link_row["speaker_id"], "linked_at": iso_from_ms(link_row["linked_at_ms"])}
            for link_row in links
        ],
        "links_truncated": link_count > len(links),
    }
