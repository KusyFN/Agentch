"""Time helpers. All persisted instants are integer milliseconds since the Unix epoch (UTC)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

Clock = Callable[[], datetime]
"""Returns the current time as a timezone-aware datetime. Injected so tests can freeze time."""

DAY_MS = 24 * 60 * 60 * 1000
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_ms(moment: datetime) -> int:
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("naive datetimes are ambiguous; attach a timezone first")
    # Integer arithmetic avoids float rounding of datetime.timestamp().
    return (moment - _EPOCH) // timedelta(milliseconds=1)


def from_ms(epoch_ms: int) -> datetime:
    return _EPOCH + timedelta(milliseconds=epoch_ms)


def iso_from_ms(epoch_ms: int | None) -> str | None:
    """Formats an instant as ISO 8601 UTC with a trailing Z, or None for a missing value."""
    if epoch_ms is None:
        return None
    return from_ms(epoch_ms).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_aware_timestamp(value: str) -> datetime | None:
    """Parses an ISO 8601 timestamp that carries an explicit UTC offset.

    Returns None for unparseable values and for timestamps without an offset,
    because a wall-clock time without a zone cannot be placed on the timeline.
    """
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def utc_offset_of(value: str | None) -> str | None:
    """The explicit UTC offset of an ISO 8601 timestamp as '+09:00', or None if it has none.

    This is only the offset the source wrote; it is not an IANA zone and says nothing
    about daylight-saving rules.
    """
    if not value:
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        offset = datetime.fromisoformat(text).utcoffset()
    except ValueError:
        return None
    if offset is None:
        return None
    sign = "-" if offset < timedelta(0) else "+"
    minutes = abs(offset) // timedelta(minutes=1)
    return f"{sign}{minutes // 60:02d}:{minutes % 60:02d}"


def local_day_bounds_ms(day: date, tz: ZoneInfo) -> tuple[int, int]:
    """Returns [start, end) of a calendar day in the given zone as epoch milliseconds."""
    start = datetime.combine(day, time.min, tzinfo=tz)
    end = datetime.combine(day + timedelta(days=1), time.min, tzinfo=tz)
    return to_ms(start), to_ms(end)
