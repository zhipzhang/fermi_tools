"""Fermi Mission Elapsed Time (MET) and UTC conversion helpers."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

SECONDS_PER_DAY = 86400.0

# Fermi MET starts at 2001-01-01T00:00:00 UTC (TAI - UTC = 32 s).
FERMI_MET_EPOCH_UTC = datetime(2001, 1, 1, 0, 0, 0, tzinfo=UTC)

# UTC leap seconds introduced after 2001-01-01 (each shifts MET - (UTC - epoch) by +1 s).
_POST_2001_LEAP_SECONDS_UTC: tuple[datetime, ...] = (
    datetime(2006, 1, 1, 0, 0, 0, tzinfo=UTC),
    datetime(2009, 1, 1, 0, 0, 0, tzinfo=UTC),
    datetime(2012, 7, 1, 0, 0, 0, tzinfo=UTC),
    datetime(2015, 7, 1, 0, 0, 0, tzinfo=UTC),
    datetime(2017, 1, 1, 0, 0, 0, tzinfo=UTC),
)


def utc_to_met(utc_timestamp: str) -> float:
    """Convert a timezone-aware ISO-8601 UTC timestamp string to Fermi MET seconds."""
    text = utc_timestamp.strip()
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp {utc_timestamp!r}: {exc}") from exc
    if dt.tzinfo is None:
        raise ValueError(
            f"Timestamp {utc_timestamp!r} must include a timezone (for example 'Z' or '+00:00')."
        )
    dt_utc = dt.astimezone(UTC)
    leap_offset = sum(1 for leap_dt in _POST_2001_LEAP_SECONDS_UTC if dt_utc >= leap_dt)
    met = (dt_utc - FERMI_MET_EPOCH_UTC).total_seconds() + leap_offset
    if met < 0.0:
        raise ValueError(f"Timestamp {utc_timestamp!r} precedes the Fermi MET epoch (2001-01-01).")
    return float(met)


def met_to_utc(met_seconds: float) -> str:
    """Convert Fermi MET seconds to an ISO-8601 UTC timestamp string."""
    if not math.isfinite(met_seconds) or met_seconds < 0.0:
        raise ValueError(f"Fermi MET seconds must be finite and >= 0, got {met_seconds!r}.")
    leap_offset = 0
    for idx, leap_dt in enumerate(_POST_2001_LEAP_SECONDS_UTC):
        leap_met = (leap_dt - FERMI_MET_EPOCH_UTC).total_seconds() + idx
        if met_seconds >= leap_met:
            leap_offset = idx + 1
    dt_utc = FERMI_MET_EPOCH_UTC + timedelta(seconds=met_seconds - leap_offset)
    if dt_utc.microsecond == 0:
        return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_time_spec(value: str | int | float | None) -> float | None:
    """Parse a time boundary (``"auto"``, numeric MET seconds, or ISO-8601 UTC).

    Returns ``None`` for ``"auto"`` or ``None``, otherwise Fermi MET seconds as ``float``.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Time value cannot be boolean: {value!r}.")
    if isinstance(value, (int, float)):
        met = float(value)
        if not math.isfinite(met) or met < 0.0:
            raise ValueError(f"Fermi MET seconds must be finite and >= 0, got {value!r}.")
        return met
    if isinstance(value, str):
        text = value.strip()
        if text.lower() == "auto":
            return None
        try:
            met = float(text)
        except ValueError:
            return utc_to_met(text)
        if not math.isfinite(met) or met < 0.0:
            raise ValueError(f"Fermi MET seconds must be finite and >= 0, got {value!r}.")
        return met
    raise ValueError(f"Unsupported time specification type: {type(value).__name__}.")
