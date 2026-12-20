"""Client-side reuse of cited daily extracts. The server remains authoritative on every call."""

from __future__ import annotations

import json
from collections.abc import Callable, MutableMapping
from datetime import date
from itertools import groupby
from typing import Any

from agentch.daily_recall import JST, Match, Matcher, TopicHighlights, recall_terms, with_context
from agentch.day_brief import ConversationBrief
from agentch.quote_source import checked_quote
from agentch.textutil import MAX_SEARCH_TERMS
from agentch.timeutil import iso_from_ms, local_day_bounds_ms, parse_aware_timestamp, to_ms

Page = dict[str, Any]
Fetch = Callable[[dict[str, Any]], Page]
_MAX_OVERVIEWS = 7


class InvalidOverview(ValueError):
    """The response cannot confirm the saved evidence. Never include excerpts in this error."""


def _check_quotes(page: Page, scope: Page) -> None:
    """A version confirms the sources, not the integrity of a connector's saved copy."""
    try:
        bounds = local_day_bounds_ms(date.fromisoformat(page["day"]), JST)
        if (scope.get("day", "今日") not in ("今日", "昨日", page["day"])
                or page["timezone"] != JST.key or page["start"] != iso_from_ms(bounds[0])
                or page["end_exclusive"] != iso_from_ms(bounds[1])):
            raise InvalidOverview
        for hit in page["results"]:
            source = checked_quote(hit, hit["recorded_at"], day_bounds=bounds)
            if (not hit["snippet"] or "recording_id" in scope
                    and source["recording_id"] != scope["recording_id"]):
                raise InvalidOverview
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        raise InvalidOverview from None


def _topic(saved: Page, q: str) -> Page | None:
    """Only a complete set of unabridged quotes can stand in for a new topic search."""
    terms = recall_terms(q)
    if not (1 <= len(q) <= 200 and 1 <= len(terms) <= MAX_SEARCH_TERMS):
        return None
    if saved["next_offset"] is not None or saved.get("omitted_segments", 0):
        return None
    hits = saved["results"]
    if any(hit["snippet_truncated"] for hit in hits):
        return None
    if saved.get("view") == "brief":
        # A brief interleaves overlapping recordings. Reconstruct timeline order before
        # looking for neighbors, which must belong to the same conversation.
        hits = sorted(hits, key=lambda h: (
            h["recorded_at"], h["citation"]["recording_id"], h["citation"]["start_ms"], h["citation"]["segment_id"],
        ))
    matches = []
    matcher = Matcher(terms)
    if matcher.track_plans:
        for hit in hits:
            matcher.note_plans(hit["snippet"], hit["spoken_within"]["end"])
    for _, group in groupby(hits, key=lambda h: h["citation"]["recording_id"]):
        rows = ({"text": hit["snippet"], "item": hit, **hit["citation"]} for hit in group)
        for row, match in with_context(rows, matcher):
            matches.append({**row["item"], "match": match.kind})
    if not matches:
        return None
    page = {k: v for k, v in saved.items() if k not in {"view", "eligible_segments", "omitted_segments"}}
    return {**page, "terms": terms, "results": matches, "version": None}


def _highlights(page: Page, limit: int) -> Page:
    selector = TopicHighlights(limit, page["terms"])
    hits = {}
    for hit in page["results"]:
        sid = hit["citation"]["segment_id"]
        stamp = parse_aware_timestamp(hit["spoken_within"]["start"])
        if stamp is None or sid in hits:
            raise InvalidOverview
        hits[sid] = hit
        selector.consider(sid, to_ms(stamp), Match(hit["match"]), hit["snippet"])
    selected = [hits[item.segment_id] for item in selector.selected()]
    return {**page, "view": "highlights", "results": selected, "eligible_segments": selector.eligible,
            "omitted_segments": selector.eligible - len(selected)}


def _conversation(page: Page, recording_id: str, limit: int) -> Page | None:
    # A whole-day brief cannot assign its aggregate midnight count to a single
    # recording. Recheck that scope on the server when even one turn is ambiguous.
    if page["ambiguous_segments"] or page["next_offset"] is not None or page.get("omitted_segments", 0):
        return None
    turns = [item for item in page["results"] if item["citation"]["recording_id"] == recording_id]
    if not turns or any(item["snippet_truncated"] for item in turns):
        return None
    turns.sort(key=lambda item: (item["citation"]["start_ms"], item["citation"]["segment_id"]))
    selector = ConversationBrief(limit)
    by_id = {}
    for item in turns:
        sid = item["citation"]["segment_id"]
        if sid in by_id:
            raise InvalidOverview
        by_id[sid] = item
        selector.consider(sid, item["speaker"]["label"], item["snippet"])
    selected = [by_id[sid] for sid in selector.selected_ids()]
    return {**page, "view": "conversation", "version": None, "results": selected,
            "eligible_segments": selector.eligible, "omitted_segments": selector.eligible - len(selected)}


class DailyMemory:
    """One reader's first-page summaries. Pass only a dedicated, trusted, insertion-ordered store.

    By default the last seven entries live in RAM until the MCP process exits. A connector can
    supply its own private string mapping for persistence. A key is a lookup hint only: 今日 and
    昨日 are always resolved anew by the server. The serialized value cannot contain a read token.
    """

    def __init__(self, saved: MutableMapping[str, str] | None = None) -> None:
        self._saved = saved if saved is not None else {}

    def _remember(self, key: str, page: Page) -> None:
        self._saved.pop(key, None)
        if page.get("version"):
            self._saved[key] = json.dumps(page, ensure_ascii=False)
        while len(self._saved) > _MAX_OVERVIEWS:
            del self._saved[next(iter(self._saved))]

    @staticmethod
    def _page(body: Page, scope: Page, *, topic: bool, view: str = "timeline") -> Page:
        if (not isinstance(body, dict) or body.get("unchanged") is not False
                or not isinstance(body.get("results"), list) or not isinstance(body.get("day"), str)
                or body.get("view", "timeline") != view):
            raise InvalidOverview
        if view in ("brief", "highlights", "conversation"):
            eligible, omitted = body.get("eligible_segments"), body.get("omitted_segments")
            if (type(eligible) is not int or type(omitted) is not int or omitted < 0
                    or len(body["results"]) + omitted != eligible or body.get("next_offset") is not None):
                raise InvalidOverview
        _check_quotes(body, scope)
        return {**body, "retrieval": "search" if topic else "overview"}

    def _lookup(
        self, key: str, q: str | None, view: str, scope: Page,
    ) -> tuple[Page, Page] | None:
        raw = self._saved.get(key)
        if raw is None:
            return None
        try:
            body = json.loads(raw)
            # A relative key can still be valid for another day. Leave that entry in place.
            if scope.get("day", "今日") not in ("今日", "昨日", body["day"]):
                return None
            saved = self._page(body, scope, topic=False, view=view)
            if not saved.get("version") or saved.get("terms") != []:
                raise InvalidOverview
            candidate = saved if q is None else _topic(saved, q)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            # A damaged private copy has no authority. Discard it and read the live source.
            self._saved.pop(key, None)
            return None
        return (saved, candidate) if candidate is not None else None

    def _find(
        self, params: Page, q: str | None, view: str,
    ) -> tuple[str, tuple[Page, Page] | None]:
        """An explicit follow-up may reuse a relative request only for its server-resolved day."""
        day = params.get("day", "今日")
        scope = [params.get("recording_id"), params.get("limit", 40)]
        if view == "brief":
            scope.append("brief")
        key = json.dumps([day, *scope])
        entry = self._lookup(key, q, view, params)
        if entry is None and day not in ("今日", "昨日"):
            for relative in ("今日", "昨日"):
                alias = json.dumps([relative, *scope])
                entry = self._lookup(alias, q, view, params)
                if entry is not None:
                    return alias, entry
        return key, entry

    def _find_conversation(self, params: Page, limit: int) -> tuple[str, Page, Page, Page] | None:
        """Prefer the exact scope, then narrow a complete day. Validate the scope we actually found."""
        day = params.get("day", "今日")
        rid = params["recording_id"]
        for scope in ({"day": day, "recording_id": rid}, {"day": day}):
            for view in ("brief", "timeline"):
                key, entry = self._find(scope, None, view)
                if entry is None:
                    continue
                saved = entry[0]
                candidate = _conversation(saved, rid, limit)
                if candidate is not None:
                    return key, scope, saved, candidate
        return None

    def recall(self, fetch: Fetch, params: dict[str, Any]) -> Page:
        """Fetch must authenticate each read and raise on HTTP or transport failure."""
        q = params.get("q")
        if q is not None and not isinstance(q, str):
            raise InvalidOverview
        view = params.get("view", "timeline")
        if view not in ("timeline", "brief", "highlights", "conversation"):
            raise InvalidOverview
        if view != "timeline" and params.get("offset", 0):
            raise InvalidOverview
        if (view == "brief" and q is not None) or (view == "highlights" and q is None):
            raise InvalidOverview
        if view == "conversation" and (q is not None or not params.get("recording_id")):
            raise InvalidOverview
        limit = params.get("limit", 40)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise InvalidOverview
        if params.get("offset", 0) != 0:
            return self._page(fetch(params), params, topic=q is not None)
        # A sample limit is the answer size, not the size of the saved overview.
        if view == "conversation":
            found = self._find_conversation(params, limit)
            if found is None:
                return self._page(fetch(params), params, topic=False, view=view)
            key, scope, saved, candidate = found
        else:
            lookup = params
            if view == "highlights":
                lookup = {k: v for k, v in params.items() if k not in ("view", "limit")}
            key, entry = self._find(lookup, q, lookup.get("view", "timeline"))
            if q is not None and entry is None:
                key, entry = self._find(lookup, q, "brief")
            if entry is None:
                page = self._page(fetch(params), params, topic=q is not None, view=view)
                if q is None:
                    self._remember(key, page)
                return page
            saved, candidate = entry
            scope = {k: v for k, v in lookup.items() if k != "q"}

        if saved.get("view") == "brief":
            scope["view"] = "brief"
        current = fetch({**scope, "known_version": saved["version"]})
        if isinstance(current, dict) and current.get("unchanged") is True:
            if (current.get("version") != saved["version"] or current.get("day") != saved["day"]
                    or current.get("view") != saved.get("view")):
                raise InvalidOverview
            if view == "highlights":
                candidate = _highlights(candidate, limit)
            return {**candidate, "retrieval": "saved"}

        page = self._page(current, scope, topic=False, view=scope.get("view", "timeline"))
        self._remember(key, page)
        if view == "conversation":
            scoped = _conversation(page, params["recording_id"], limit)
            if scoped is not None:
                return scoped
            pinned = {**params, "day": page["day"]}
            return self._page(fetch(pinned), pinned, topic=False, view=view)
        if q is None:
            return page
        # The validation and a targeted read can straddle midnight. Pin the server's day.
        pinned = {**params, "day": page["day"]}
        return self._page(fetch(pinned), pinned, topic=True, view=view)
