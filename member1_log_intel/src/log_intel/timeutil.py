"""Timestamp parsing with explicit, recorded semantics.

Output is always canonical UTC: ``YYYY-MM-DDTHH:MM:SS.ffffffZ`` or ``None``.
Nothing is silently reinterpreted: every result carries a status.

Statuses
--------
ok             timezone-aware input, converted to UTC
assumed_tz     naive input, configured ``default_tz`` applied (policy=assume_tz)
naive_unknown  naive input, kept as unknown (policy=unknown)
naive_rejected naive input, event must be rejected (policy=reject)
missing        no timestamp present
missing_year   timestamp without a year (syslog) and no year_hint configured
invalid        present but not parseable / impossible calendar value
out_of_range   parseable but year outside [min_year, max_year]
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any, NamedTuple, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

NAIVE_POLICIES = ("assume_tz", "unknown", "reject")
TIMESTAMP_STATUSES = (
    "ok", "assumed_tz", "naive_unknown", "naive_rejected",
    "missing", "missing_year", "invalid", "out_of_range",
)
DEFAULT_MIN_YEAR = 1970
DEFAULT_MAX_YEAR = 2100


class TimestampResult(NamedTuple):
    iso: Optional[str]
    status: str


def resolve_tz(name: str) -> tzinfo:
    if name.upper() in ("UTC", "Z"):
        return timezone.utc
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"unknown timezone: {name!r}") from exc


_ISO = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[T\s-](\d{2})[:.](\d{2})[:.](\d{2})"
    r"(?:[.,](\d{1,9}))?\s*(Z|[+-]\d{2}:?\d{2})?$"
)
_NUMERIC = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_SYSLOG = re.compile(r"^([A-Za-z]{3})\s+(\d{1,2})\s+(\d{2}):(\d{2}):(\d{2})$")


def _fmt(dt_utc: datetime) -> str:
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _finish(dt: datetime, status: str, min_year: int, max_year: int) -> TimestampResult:
    try:
        dt_utc = dt.astimezone(timezone.utc)
    except (OverflowError, ValueError, OSError):
        return TimestampResult(None, "out_of_range")
    if not (min_year <= dt_utc.year <= max_year):
        return TimestampResult(None, "out_of_range")
    return TimestampResult(_fmt(dt_utc), status)


def _from_epoch(x: float, min_year: int, max_year: int) -> TimestampResult:
    ax = abs(x)
    if ax < 1e11:
        secs = x
    elif ax < 1e14:
        secs = x / 1e3
    elif ax < 1e17:
        secs = x / 1e6
    else:
        return TimestampResult(None, "out_of_range")
    try:
        dt = datetime.fromtimestamp(secs, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return TimestampResult(None, "out_of_range")
    return _finish(dt, "ok", min_year, max_year)


def parse_timestamp(
    value: Any,
    *,
    naive_policy: str = "assume_tz",
    default_tz: str = "UTC",
    year_hint: Optional[int] = None,
    min_year: int = DEFAULT_MIN_YEAR,
    max_year: int = DEFAULT_MAX_YEAR,
) -> TimestampResult:
    if naive_policy not in NAIVE_POLICIES:
        raise ValueError(f"naive_policy must be one of {NAIVE_POLICIES}")
    if value is None:
        return TimestampResult(None, "missing")
    if isinstance(value, bool):
        return TimestampResult(None, "invalid")
    if isinstance(value, (int, float)):
        if value != value or value in (float("inf"), float("-inf")):
            return TimestampResult(None, "invalid")
        return _from_epoch(float(value), min_year, max_year)
    if not isinstance(value, str):
        return TimestampResult(None, "invalid")
    s = value.strip()
    if not s:
        return TimestampResult(None, "missing")
    if _NUMERIC.match(s):
        try:
            return _from_epoch(float(s), min_year, max_year)
        except (ValueError, OverflowError):
            return TimestampResult(None, "invalid")

    m = _ISO.match(s)
    if m:
        y, mo, d, hh, mi, ss, frac, off = m.groups()
        micro = int((frac or "0").ljust(6, "0")[:6])
        try:
            naive = datetime(int(y), int(mo), int(d), int(hh), int(mi), int(ss), micro)
        except ValueError:
            return TimestampResult(None, "invalid")
        if off is not None:
            if off == "Z":
                tz: tzinfo = timezone.utc
            else:
                sign = 1 if off[0] == "+" else -1
                digits = off[1:].replace(":", "")
                oh, om = int(digits[:2]), int(digits[2:])
                if oh > 23 or om > 59:
                    return TimestampResult(None, "invalid")
                tz = timezone(sign * timedelta(hours=oh, minutes=om))
            return _finish(naive.replace(tzinfo=tz), "ok", min_year, max_year)
        return _naive(naive, naive_policy, default_tz, min_year, max_year)

    m = _SYSLOG.match(s)
    if m:
        mon, day, hh, mi, ss = m.groups()
        if mon.lower() not in _MONTHS:
            return TimestampResult(None, "invalid")
        if year_hint is None:
            return TimestampResult(None, "missing_year")
        try:
            naive = datetime(year_hint, _MONTHS[mon.lower()], int(day), int(hh), int(mi), int(ss))
        except ValueError:
            return TimestampResult(None, "invalid")
        return _naive(naive, naive_policy, default_tz, min_year, max_year)

    return TimestampResult(None, "invalid")


def _naive(naive: datetime, policy: str, default_tz: str, min_year: int, max_year: int) -> TimestampResult:
    if policy == "reject":
        return TimestampResult(None, "naive_rejected")
    if policy == "unknown":
        return TimestampResult(None, "naive_unknown")
    return _finish(naive.replace(tzinfo=resolve_tz(default_tz)), "assumed_tz", min_year, max_year)


def iso_to_datetime(iso: str) -> datetime:
    """Parse a canonical/tz-aware ISO string. Raises ValueError if naive."""
    dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        raise ValueError("timestamp is not timezone-aware")
    return dt
