"""FR-05.2: opt-in literal relevance order for search, compared against the default time order.

order=relevance must return exactly the same candidates as the default (same filters, erasure,
text source); only their order changes. All texts are synthetic (see search_relevance_cases).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from conftest import Harness, standard_wav, texts_script
from search_relevance_cases import CASES, CORRECTED_ORIGINAL, CORRECTED_TEXT, NEW, OLD, Case
from test_segment_erasure import _erase

from agentch.mcp_server import McpServer
from agentch.providers import FakeTranscriptionProvider


class _Corpus:
    def __init__(self, harness: Harness, seed: int) -> None:
        self.harness = harness
        self.seed = seed
        self.texts: dict[str, list[str]] = {}
        self.worker = harness.make_worker(FakeTranscriptionProvider(script=texts_script(self.texts)))

    def add(self, text: str, recorded_at: str | None) -> str:
        self.seed += 1
        kwargs = {"recorded_at": recorded_at} if recorded_at else {}
        recording_id = self.harness.upload_ok(standard_wav(seed=self.seed), **kwargs)
        self.texts[recording_id] = [text]
        return recording_id

    def drain(self) -> None:
        self.harness.drain(self.worker)


def _ids(body: dict[str, Any]) -> list[tuple[str, int]]:
    return [(r["citation"]["recording_id"], r["citation"]["segment_id"]) for r in body["results"]]


def _keys(body: dict[str, Any], by_recording: dict[str, str]) -> list[str]:
    return [by_recording[r["citation"]["recording_id"]] for r in body["results"]]


def _load_case(harness: Harness, case: Case, seed: int) -> dict[str, str]:
    corpus = _Corpus(harness, seed)
    by_recording = {corpus.add(doc.text, doc.recorded_at): doc.key for doc in case.docs}
    corpus.drain()
    return by_recording


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_labeled_fixture_old_vs_opt_in(harness: Harness, case: Case) -> None:
    by_recording = _load_case(harness, case, seed=800)
    old = harness.search(case.query)
    new = harness.search(case.query, order="relevance")

    # Same candidates, same citations; only the order may differ.
    assert sorted(_ids(old)) == sorted(_ids(new))
    expected_matches = {d.key for d in case.docs if d.label != "non_match"}
    assert set(_keys(new, by_recording)) == expected_matches
    assert "order" not in old and new["order"] == "relevance"
    assert all("relevance" not in r for r in old["results"])

    if case.relevance_top is not None:
        assert _keys(new, by_recording)[0] == case.relevance_top
        if not case.limitation:
            # Focused evidence is older, so the default order shows a scattered mention first.
            assert _keys(old, by_recording)[0] != case.relevance_top


def test_adversarial_fixture_top_one_summary(harness: Harness) -> None:
    """Top-1 hit count over the non-limitation ranking cases: default order vs opt-in.

    The fixture is deliberately adversarial to the default order (every focused segment is
    older than its distractor), so time scores 0 by construction. This is a regression check
    for the rank keys, not a representative benchmark or evidence of better real-world search.
    """
    hits = {"time": 0, "relevance": 0}
    ranked = [c for c in CASES if c.relevance_top is not None and not c.limitation]
    for index, case in enumerate(ranked):
        by_recording = _load_case(harness, case, seed=900 + index * 10)
        for order in hits:
            body = harness.search(case.query, order=order)
            keys = [by_recording[r["citation"]["recording_id"]] for r in body["results"]
                    if r["citation"]["recording_id"] in by_recording]
            hits[order] += keys[:1] == [case.relevance_top]
    assert hits == {"time": 0, "relevance": len(ranked)}


def test_relevance_reports_transparent_rank_keys(harness: Harness) -> None:
    by_recording = _load_case(harness, CASES[0], seed=700)
    body = harness.search("見積書 送付", order="relevance")
    top, second = body["results"]
    assert by_recording[top["citation"]["recording_id"]] == "focused"
    assert top["relevance"]["phrase"] is True and second["relevance"]["phrase"] is False
    assert top["relevance"]["window_chars"] == len("見積書送付")
    assert 0 < top["relevance"]["match_permille"] <= 1000
    assert "score" not in json.dumps(body) and "confidence" not in json.dumps(body)


def test_window_uses_first_occurrences_regardless_of_query_order(harness: Harness) -> None:
    corpus = _Corpus(harness, 1050)
    # First 予算 at 0, first 承認 at 6; the later, adjacent 予算 at 10 does not tighten the window.
    corpus.add("予算は後で。承認前に予算", OLD)
    corpus.drain()
    windows = [
        harness.search(query, order="relevance")["results"][0]["relevance"]["window_chars"]
        for query in ("予算 承認", "承認 予算")
    ]
    assert windows == [len("予算は後で。承認"), len("予算は後で。承認")]


def test_ties_fall_back_to_time_order_and_pages_are_stable(harness: Harness) -> None:
    corpus = _Corpus(harness, 1000)
    same = [corpus.add("鍵の件", at) for at in (OLD, NEW, "2026-11-28T10:00:00+09:00")]
    corpus.add("鍵", OLD)  # denser single-character match ranks first
    corpus.drain()

    full = harness.search("鍵", order="relevance", limit=100)
    paged: list[tuple[str, int]] = []
    offset: int | None = 0
    while offset is not None:
        page = harness.search("鍵", order="relevance", limit=1, offset=offset)
        paged += _ids(page)
        offset = page["next_offset"]
    assert paged == _ids(full) and len(set(paged)) == 4
    # Equal rank keys: newest trusted recording first, exactly as the default order.
    tied = [rid for rid, _ in _ids(full)[1:]]
    assert tied == [same[1], same[2], same[0]]
    assert harness.search("鍵", order="relevance") == harness.search("鍵", order="relevance")


def test_filters_erasure_and_text_source_are_unchanged(harness: Harness) -> None:
    corpus = _Corpus(harness, 1100)
    trusted = corpus.add("会議資料を共有します", OLD)
    unknown_time = corpus.add("会議資料は後で", None)
    erased = corpus.add("会議の資料メモ", NEW)
    corrected = corpus.add(CORRECTED_ORIGINAL, OLD)
    corpus.drain()

    def same_set(**params: Any) -> list[tuple[str, int]]:
        old, new = harness.search("会議 資料", **params), harness.search("会議 資料", order="relevance", **params)
        assert sorted(_ids(old)) == sorted(_ids(new))
        return _ids(new)

    dated = same_set(from_date="2026-11-01", to_date="2026-11-30")
    assert unknown_time not in {rid for rid, _ in dated}
    assert {rid for rid, _ in same_set(speaker_label="unknown")} == {trusted, unknown_time, erased}

    (erased_sid,) = [sid for rid, sid in same_set() if rid == erased]
    _erase(harness, erased, erased_sid)
    assert erased not in {rid for rid, _ in same_set()}

    segment = harness.get(f"/v1/recordings/{corrected}/segments").json()["segments"][0]
    response = harness.client.post(
        f"/v1/admin/recordings/{corrected}/segments/{segment['citation']['segment_id']}/corrections",
        headers=harness.auth("admin"), json={"text": CORRECTED_TEXT},
    )
    assert response.status_code == 200, response.text
    # The corrected-away word is gone from current text in either order...
    assert harness.search("明日", order="relevance")["results"] == []
    # ...and only an explicit original-text request returns it, with the same citation.
    (hit,) = harness.search("明日", order="relevance", text_source="original")["results"]
    assert hit["citation"] == segment["citation"] and hit["transcript"]["superseded"] is True


def test_invalid_order_is_rejected_and_wildcards_stay_literal(harness: Harness) -> None:
    assert harness.get("/v1/search", q="鍵", order="semantic").status_code == 422
    corpus = _Corpus(harness, 1200)
    corpus.add("100%の確認", OLD)
    corpus.add("100の確認", NEW)
    corpus.drain()
    assert [r["snippet"] for r in harness.search("%", order="relevance")["results"]] == ["100%の確認"]
    assert harness.search("_", order="relevance")["results"] == []


def test_mcp_search_passes_order(harness: Harness) -> None:
    by_recording = _load_case(harness, CASES[3], seed=1300)
    server = McpServer(harness.client, harness.tokens["read"])
    response = server.handle_message({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "search_transcripts", "arguments": {"query": "会議 資料", "order": "relevance"}},
    })
    assert response is not None and response["result"]["isError"] is False
    payload = json.loads(response["result"]["content"][0]["text"])
    assert payload["order"] == "relevance"
    assert by_recording[payload["results"][0]["citation"]["recording_id"]] == "focused"
