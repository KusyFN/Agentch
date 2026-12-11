"""FR-07.2 usage/savings report: admin-only, bounded, timezone-correct, read-only.

All rows are synthetic and written directly to a temporary database. Rates are made-up
test numbers, not real provider prices. No network or credentials are used.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from typing import Any

import pytest
from conftest import Harness

from agentch.db import connect, transaction
from agentch.timeutil import to_ms

REPORT = "/v1/admin/usage/report"
# Asia/Tokyo is UTC+9: 2026-11-30T15:00Z is 2026-12-01T00:00 local.
TOKYO_DEC_1_START = to_ms(datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc))
RATE = {"rate_provider": "openai", "rate_model": "synthetic-model", "currency": "XTS"}


class Rows:
    def __init__(self, harness: Harness) -> None:
        self.conn = connect(harness.settings.db_path)
        self.token_id = self.conn.execute("SELECT id FROM api_tokens WHERE scope = 'ingest'").fetchone()["id"]
        self.count = 0

    def recording(self, received_at_ms: int, duration_ms: int | None = None, speech_ms: int | None = None) -> str:
        self.count += 1
        recording_id = f"rec_{self.count:032x}"
        with transaction(self.conn):
            self.conn.execute(
                """INSERT INTO recordings (id, source, ingest_token_id, content_sha256, byte_size, recorded_at_trusted,
                       recorded_at_basis, occurred_at_ms, received_at_ms, audio_expires_at_ms, duration_ms, speech_ms,
                       status)
                   VALUES (?, 'manual', ?, ?, 1, 0, 'server_received', ?, ?, ?, ?, ?, 'queued')""",
                (recording_id, self.token_id, f"{self.count:064x}", received_at_ms, received_at_ms,
                 received_at_ms + 10**9, duration_ms, speech_ms),
            )
        return recording_id

    def chunk(self, recording_id: str, index: int = 0) -> int:
        with transaction(self.conn):
            file_id = self.conn.execute(
                """INSERT INTO audio_files (recording_id, kind, relative_path, byte_size, created_at_ms, expires_at_ms)
                   VALUES (?, 'chunk', ?, 1, 0, 1)""",
                (recording_id, f"{recording_id}/{index}.wav"),
            ).lastrowid
            return self.conn.execute(
                """INSERT INTO chunks (recording_id, chunk_index, start_ms, end_ms, audio_file_id, status)
                   VALUES (?, ?, 0, 1000, ?, 'pending')""",
                (recording_id, index, file_id),
            ).lastrowid

    def event(
        self, recording_id: str, at_ms: int, audio_ms: int, outcome: str = "success",
        provider: str = "openai", model: str = "synthetic-model", chunk_id: int | None = None,
    ) -> None:
        with transaction(self.conn):
            self.conn.execute(
                """INSERT INTO usage_events (recording_id, chunk_id, provider, model, audio_ms, request_bytes, outcome,
                       created_at_ms) VALUES (?, ?, ?, ?, ?, 100, ?, ?)""",
                (recording_id, chunk_id, provider, model, audio_ms, outcome, at_ms),
            )


@pytest.fixture
def rows(harness: Harness) -> Any:
    helper = Rows(harness)
    yield helper
    helper.conn.close()


def report(harness: Harness, **params: Any) -> dict[str, Any]:
    response = harness.get(REPORT, scope="admin", **params)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("scope", ["ingest", "read"])
def test_report_is_admin_only(harness: Harness, scope: str) -> None:
    params = {"from_date": "2026-12-01", "to_date": "2026-12-01"}
    assert harness.get(REPORT, scope=scope, **params).status_code == 403
    assert harness.client.get(REPORT, params=params).status_code == 401
    assert harness.get(REPORT, scope="admin", **params).status_code == 200


@pytest.mark.parametrize(
    ("params", "code"),
    [
        ({"from_date": "2026-12-02", "to_date": "2026-12-01"}, "invalid_date_range"),
        ({"from_date": "2025-01-01", "to_date": "2026-01-02"}, "date_range_too_long"),
        ({"from_date": "2026-12-01", "to_date": "2026-12-01", "rate_provider": "openai"}, "incomplete_rate"),
    ],
)
def test_invalid_ranges_and_partial_rates_are_rejected(harness: Harness, params: dict[str, str], code: str) -> None:
    response = harness.get(REPORT, scope="admin", **params)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == code


@pytest.mark.parametrize("params", [{"from_date": "2026-12-01"}, {"to_date": "2026-12-01"}, {}])
def test_both_dates_are_required(harness: Harness, params: dict[str, str]) -> None:
    assert harness.get(REPORT, scope="admin", **params).status_code == 422


@pytest.mark.parametrize("bad", ["-1", "1e3", "NaN", "Infinity", "1.", "abc"])
def test_rate_must_be_plain_non_negative_decimal(harness: Harness, bad: str) -> None:
    params = {"from_date": "2026-12-01", "to_date": "2026-12-01", **RATE, "rate_per_audio_minute": bad}
    assert harness.get(REPORT, scope="admin", **params).status_code == 422


def test_local_midnight_and_month_boundaries(harness: Harness, rows: Rows) -> None:
    recording = rows.recording(TOKYO_DEC_1_START - 1, duration_ms=60_000, speech_ms=40_000)
    rows.recording(TOKYO_DEC_1_START, duration_ms=30_000, speech_ms=30_000)
    rows.event(recording, TOKYO_DEC_1_START - 1, 1_000)
    rows.event(recording, TOKYO_DEC_1_START, 2_000)

    body = report(harness, from_date="2026-11-30", to_date="2026-12-01")

    assert body["budget_cap_enforced"] is False and body["is_quota"] is False
    assert [month["month"] for month in body["months"]] == ["2026-11", "2026-12"]
    assert [day["date"] for day in body["days"]] == ["2026-11-30", "2026-12-01"]
    november, december = body["months"]
    assert november["source"]["source_decoded_ms"] == 60_000
    assert november["source"]["silence_removed_ms"] == 20_000
    assert december["source"]["silence_removed_ms"] == 0
    assert november["providers"][0]["audio_ms_succeeded"] == 1_000
    assert december["providers"][0]["audio_ms_succeeded"] == 2_000

    only_december = report(harness, from_date="2026-12-01", to_date="2026-12-01")
    assert [day["date"] for day in only_december["days"]] == ["2026-12-01"]
    assert only_december["days"][0]["providers"][0]["attempts_recorded"] == 1


def test_unknown_source_duration_is_counted_but_not_summed(harness: Harness, rows: Rows) -> None:
    rows.recording(TOKYO_DEC_1_START + 1)  # not decoded yet
    rows.recording(TOKYO_DEC_1_START + 2, duration_ms=10_000)  # duration known, speech unknown
    rows.recording(TOKYO_DEC_1_START + 3, duration_ms=10_000, speech_ms=4_000)

    (day,) = report(harness, from_date="2026-12-01", to_date="2026-12-01")["days"]

    assert day["source"] == {
        "recordings_received": 3,
        "recordings_duration_measured": 2,
        "recordings_duration_unknown": 1,
        "source_decoded_ms": 20_000,
        "recordings_speech_measured": 1,
        "speech_kept_ms": 4_000,
        "silence_removed_ms": 6_000,
    }
    assert day["providers"] == []


def test_errors_are_separate_and_never_priced(harness: Harness, rows: Rows) -> None:
    recording = rows.recording(TOKYO_DEC_1_START)
    chunk = rows.chunk(recording)
    rows.event(recording, TOKYO_DEC_1_START + 10, 30_000, "retryable_error", chunk_id=chunk)
    rows.event(recording, TOKYO_DEC_1_START + 20, 30_000, "permanent_error", chunk_id=chunk)
    rows.event(recording, TOKYO_DEC_1_START + 30, 30_000, "success", chunk_id=chunk)

    (provider,) = report(
        harness, from_date="2026-12-01", to_date="2026-12-01", **RATE, rate_per_audio_minute="0.5"
    )["days"][0]["providers"]

    assert provider["attempts_recorded"] == 3 and provider["audio_ms_attempted"] == 90_000
    assert (provider["succeeded"], provider["retryable_errors"], provider["permanent_errors"]) == (1, 1, 1)
    assert provider["audio_ms_succeeded"] == 30_000
    assert provider["audio_ms_error_billing_unknown"] == 60_000
    assert provider["chunks_with_repeated_attempts"] == 1 and provider["repeated_chunk_attempts"] == 2
    assert provider["recordings_with_repeated_attempts"] == 1
    assert provider["chunks_succeeded_more_than_once"] == 0
    # 0.5 minutes of successful audio at 0.5 per minute; the 1 minute of errors is excluded.
    assert provider["estimated_cost"] == {"amount": "0.250000", "currency": "XTS"}


@pytest.mark.parametrize(("rate", "expected"), [("0", "0.000000"), ("0.006", "0.009000"), ("12.5", "18.750000")])
def test_different_and_zero_rates_use_exact_decimal(harness: Harness, rows: Rows, rate: str, expected: str) -> None:
    recording = rows.recording(TOKYO_DEC_1_START)
    rows.event(recording, TOKYO_DEC_1_START, 90_000)

    body = report(harness, from_date="2026-12-01", to_date="2026-12-01", **RATE, rate_per_audio_minute=rate)

    assert body["rate"]["source"] == "request_parameter"
    assert body["months"][0]["providers"][0]["estimated_cost"] == {"amount": expected, "currency": "XTS"}


@pytest.mark.parametrize(
    "params",
    [
        {"from_date": "9999-12-31", "to_date": "9999-12-31"},
        {"from_date": "9999-12-30", "to_date": "9999-12-31"},
        {"from_date": "0001-01-01", "to_date": "0001-01-01"},
    ],
)
def test_calendar_edge_dates_are_rejected_not_overflowed(harness: Harness, params: dict[str, str]) -> None:
    response = harness.get(REPORT, scope="admin", **params)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "date_out_of_range"


def test_near_edge_dates_still_work(harness: Harness) -> None:
    assert report(harness, from_date="9999-12-30", to_date="9999-12-30")["days"] == []
    assert report(harness, from_date="0001-01-02", to_date="0001-01-02")["days"] == []


def test_high_rate_estimate_is_rounded_once_from_the_exact_value(harness: Harness, rows: Rows) -> None:
    rate = "999999999999.999999999999"  # the largest value the rate pattern accepts
    audio_ms = 2_000_000_001  # product has ~34 significant digits, beyond the default 28
    recording = rows.recording(TOKYO_DEC_1_START)
    rows.event(recording, TOKYO_DEC_1_START, audio_ms)

    body = report(harness, from_date="2026-12-01", to_date="2026-12-01", **RATE, rate_per_audio_minute=rate)

    exact = Fraction(Decimal(rate)) * audio_ms / 60_000
    scaled = exact * 10**6
    rounded = int(scaled) + (1 if scaled - int(scaled) >= Fraction(1, 2) else 0)  # half-up, positive
    expected = f"{rounded // 10**6}.{rounded % 10**6:06d}"
    assert body["days"][0]["providers"][0]["estimated_cost"] == {"amount": expected, "currency": "XTS"}


def test_cost_is_null_without_exact_rate_match_and_for_fake(harness: Harness, rows: Rows) -> None:
    recording = rows.recording(TOKYO_DEC_1_START)
    rows.event(recording, TOKYO_DEC_1_START, 60_000, model="other-model")
    rows.event(recording, TOKYO_DEC_1_START, 60_000, provider="fake", model="synthetic-model")

    with_rate = report(harness, from_date="2026-12-01", to_date="2026-12-01", **RATE, rate_per_audio_minute="1")
    without_rate = report(harness, from_date="2026-12-01", to_date="2026-12-01")

    statuses = {(p["provider"], p["model"]): p for p in with_rate["days"][0]["providers"]}
    assert statuses[("fake", "synthetic-model")]["estimated_cost"] is None
    assert statuses[("fake", "synthetic-model")]["cost_status"] == "not_billable_offline_provider"
    assert statuses[("openai", "other-model")]["estimated_cost"] is None
    assert statuses[("openai", "other-model")]["cost_status"] == "unknown_no_rate_supplied"
    assert without_rate["rate"] is None
    assert all(p["estimated_cost"] is None for p in without_rate["days"][0]["providers"])


def test_legacy_usage_response_is_unchanged(harness: Harness, rows: Rows) -> None:
    recording = rows.recording(TOKYO_DEC_1_START)
    rows.event(recording, TOKYO_DEC_1_START, 1_000, "permanent_error")

    body = harness.get("/v1/admin/usage", scope="admin").json()

    assert set(body) == {"budget_cap_enforced", "timezone", "days"}
    assert set(body["days"][0]) == {
        "date", "provider", "model", "calls", "succeeded", "retryable_errors", "permanent_errors",
        "audio_ms_sent", "request_bytes", "input_tokens", "output_tokens",
    }
