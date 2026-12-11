"""Usage and savings report (FR-07.2): a read-only view over existing tables, never a quota.

Nothing here limits, alerts on or blocks work. It only aggregates rows already stored:

- `recordings` (by receive time): decoded source duration and the VAD-kept speech
  duration, when the worker measured them. Removed silence is reported only for
  recordings where both values are known.
- `usage_events` (by event time): one row per provider call whose outcome the worker
  recorded. Error rows cannot tell whether the audio reached the provider or was billed,
  so their audio is kept apart from successful audio and never priced.

Cost is only estimated when the caller passes an explicit rate and currency for one exact
provider/model. The estimate covers successful calls only, is not actual billing, and is
never computed for the offline `fake` provider.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Any
from zoneinfo import ZoneInfo

from agentch.timeutil import from_ms, local_day_bounds_ms

MAX_REPORT_DAYS = 366
NON_BILLABLE_PROVIDERS = frozenset({"fake"})
_COST_QUANTUM = Decimal("0.000001")
_MS_PER_MINUTE = Decimal(60_000)
_COST_PRECISION = 80


@dataclass(frozen=True)
class AudioMinuteRate:
    """Operator-supplied price per minute of successfully transcribed audio for one provider/model."""

    provider: str
    model: str
    per_audio_minute: Decimal
    currency: str


def _provider_bucket() -> dict[str, Any]:
    return {
        "attempts_recorded": 0,
        "audio_ms_attempted": 0,
        "succeeded": 0,
        "audio_ms_succeeded": 0,
        "retryable_errors": 0,
        "permanent_errors": 0,
        "audio_ms_error_billing_unknown": 0,
        "request_bytes": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "chunk_attempts": defaultdict(int),
        "chunk_successes": defaultdict(int),
    }


def _source_bucket() -> dict[str, Any]:
    return {
        "recordings_received": 0,
        "recordings_duration_measured": 0,
        "recordings_duration_unknown": 0,
        "source_decoded_ms": 0,
        "recordings_speech_measured": 0,
        "speech_kept_ms": 0,
        "silence_removed_ms": 0,
    }


def build_usage_report(
    conn: sqlite3.Connection, tz: ZoneInfo, timezone_name: str, from_date: date, to_date: date,
    rate: AudioMinuteRate | None,
) -> dict[str, Any]:
    start_ms = local_day_bounds_ms(from_date, tz)[0]
    end_ms = local_day_bounds_ms(to_date, tz)[1]

    def local_day(epoch_ms: int) -> date:
        return from_ms(epoch_ms).astimezone(tz).date()

    sources: dict[str, dict[str, dict[str, Any]]] = {"day": defaultdict(_source_bucket), "month": defaultdict(_source_bucket)}
    for row in conn.execute(
        """SELECT received_at_ms, duration_ms, speech_ms FROM recordings
           WHERE received_at_ms >= ? AND received_at_ms < ?""",
        (start_ms, end_ms),
    ):
        day = local_day(row["received_at_ms"])
        for bucket in (sources["day"][day.isoformat()], sources["month"][day.strftime("%Y-%m")]):
            _add_source(bucket, row["duration_ms"], row["speech_ms"])

    providers: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {
        "day": defaultdict(_provider_bucket), "month": defaultdict(_provider_bucket)
    }
    for row in conn.execute(
        """SELECT recording_id, chunk_id, provider, model, outcome, audio_ms, request_bytes, input_tokens,
                  output_tokens, created_at_ms
           FROM usage_events WHERE created_at_ms >= ? AND created_at_ms < ? ORDER BY created_at_ms, id""",
        (start_ms, end_ms),
    ):
        day = local_day(row["created_at_ms"])
        for period, key in (("day", day.isoformat()), ("month", day.strftime("%Y-%m"))):
            _add_event(providers[period][(key, row["provider"], row["model"])], row)

    return {
        "report": "usage_savings",
        "budget_cap_enforced": False,
        "is_quota": False,
        "timezone": timezone_name,
        "from_date": from_date.isoformat(),
        "to_date": to_date.isoformat(),
        "rate": _rate_view(rate),
        "months": _periods("month", sources["month"], providers["month"], rate),
        "days": _periods("date", sources["day"], providers["day"], rate),
        "limitations": LIMITATIONS,
    }


LIMITATIONS = (
    "Source durations are grouped by server receive time; provider usage is grouped by the time the outcome "
    "was recorded, so one recording can appear in different periods.",
    "Duration and kept speech exist only after the worker decoded the recording; others count as unknown.",
    "Error outcomes cannot show whether audio reached the provider or was billed; their audio is reported "
    "separately as billing unknown and is never priced.",
    "A provider call whose worker was lost before recording the outcome has no usage row and is not counted.",
    "Repeated attempts are counted only when several rows for the same chunk fall inside the requested range.",
    "estimated_cost uses only the rate supplied with this request and successful audio; it excludes failures "
    "and is not actual provider billing.",
)


def _add_source(bucket: dict[str, Any], duration_ms: int | None, speech_ms: int | None) -> None:
    bucket["recordings_received"] += 1
    if duration_ms is None:
        bucket["recordings_duration_unknown"] += 1
        return
    bucket["recordings_duration_measured"] += 1
    bucket["source_decoded_ms"] += duration_ms
    if speech_ms is not None:
        bucket["recordings_speech_measured"] += 1
        bucket["speech_kept_ms"] += speech_ms
        bucket["silence_removed_ms"] += max(0, duration_ms - speech_ms)


def _add_event(bucket: dict[str, Any], row: sqlite3.Row) -> None:
    bucket["attempts_recorded"] += 1
    bucket["audio_ms_attempted"] += row["audio_ms"]
    bucket["request_bytes"] += row["request_bytes"]
    bucket["input_tokens"] += row["input_tokens"] or 0
    bucket["output_tokens"] += row["output_tokens"] or 0
    if row["outcome"] == "success":
        bucket["succeeded"] += 1
        bucket["audio_ms_succeeded"] += row["audio_ms"]
    else:
        bucket["retryable_errors" if row["outcome"] == "retryable_error" else "permanent_errors"] += 1
        bucket["audio_ms_error_billing_unknown"] += row["audio_ms"]
    if row["chunk_id"] is not None:
        bucket["chunk_attempts"][(row["recording_id"], row["chunk_id"])] += 1
        if row["outcome"] == "success":
            bucket["chunk_successes"][(row["recording_id"], row["chunk_id"])] += 1


def _periods(
    period_key: str, sources: dict[str, dict[str, Any]], providers: dict[tuple[str, str, str], dict[str, Any]],
    rate: AudioMinuteRate | None,
) -> list[dict[str, Any]]:
    by_period: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (period, provider, model), bucket in sorted(providers.items()):
        by_period[period].append(_provider_view(provider, model, bucket, rate))
    return [
        {period_key: period, "source": sources.get(period, _source_bucket()), "providers": by_period.get(period, [])}
        for period in sorted(set(sources) | set(by_period))
    ]


def _provider_view(provider: str, model: str, bucket: dict[str, Any], rate: AudioMinuteRate | None) -> dict[str, Any]:
    attempts = bucket["chunk_attempts"]
    repeated = {key for key, count in attempts.items() if count > 1}
    view = {key: value for key, value in bucket.items() if key not in ("chunk_attempts", "chunk_successes")}
    view.update(
        provider=provider,
        model=model,
        chunks_with_repeated_attempts=len(repeated),
        repeated_chunk_attempts=sum(attempts[key] - 1 for key in repeated),
        recordings_with_repeated_attempts=len({recording_id for recording_id, _ in repeated}),
        chunks_succeeded_more_than_once=sum(1 for count in bucket["chunk_successes"].values() if count > 1),
        **_cost(provider, model, bucket["audio_ms_succeeded"], rate),
    )
    return view


def _cost(provider: str, model: str, success_ms: int, rate: AudioMinuteRate | None) -> dict[str, Any]:
    if provider in NON_BILLABLE_PROVIDERS:
        return {"estimated_cost": None, "cost_status": "not_billable_offline_provider"}
    if rate is None or rate.provider != provider or rate.model != model:
        return {"estimated_cost": None, "cost_status": "unknown_no_rate_supplied"}
    # The default 28-digit context would round the product of a large summed duration and a
    # 24-digit rate before the final quantize (double rounding) or raise on quantize. A wide local
    # context keeps the product and division exact enough that only the final rounding applies.
    with localcontext() as ctx:
        ctx.prec = _COST_PRECISION
        amount = (Decimal(success_ms) * rate.per_audio_minute / _MS_PER_MINUTE).quantize(_COST_QUANTUM, ROUND_HALF_UP)
    return {
        "estimated_cost": {"amount": str(amount), "currency": rate.currency},
        "cost_status": "estimate_successful_audio_only_not_actual_billing",
    }


def _rate_view(rate: AudioMinuteRate | None) -> dict[str, str] | None:
    if rate is None:
        return None
    return {
        "provider": rate.provider,
        "model": rate.model,
        "per_audio_minute": str(rate.per_audio_minute),
        "currency": rate.currency,
        "source": "request_parameter",
    }
