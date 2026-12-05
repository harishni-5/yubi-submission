"""Day-count conventions.

All functions are pure and deterministic. Dates are ``datetime.date``.
Supported conventions (the ones that actually appear in Indian and global
fixed-income term sheets):

* ``ACT/365F``  - Actual/365 Fixed. FIMMDA / SEBI convention for Indian
  corporate bonds and the default throughout TrueMark.
* ``ACT/360``   - money-market convention (CP / CD).
* ``30/360``    - US (NASD) 30/360 bond basis.
* ``30E/360``   - Eurobond basis.
* ``ACT/ACT``   - ISDA actual/actual (splits the period across calendar years).
"""
from __future__ import annotations

from datetime import date

SUPPORTED = ("ACT/365F", "ACT/360", "30/360", "30E/360", "ACT/ACT")

_ALIASES = {
    "ACT/365": "ACT/365F",
    "ACTUAL/365": "ACT/365F",
    "ACTUAL/365F": "ACT/365F",
    "ACTUAL/365 FIXED": "ACT/365F",
    "ACT/365 FIXED": "ACT/365F",
    "ACTUAL/360": "ACT/360",
    "30/360 US": "30/360",
    "BOND BASIS": "30/360",
    "30E/360 EUROBOND": "30E/360",
    "EUROBOND BASIS": "30E/360",
    "ACTUAL/ACTUAL": "ACT/ACT",
    "ACT/ACT ISDA": "ACT/ACT",
}


def normalize(convention: str) -> str:
    """Map free-text conventions (e.g. from a term sheet) to a canonical code."""
    key = convention.strip().upper().replace("ACTUAL", "ACTUAL")
    key = " ".join(key.split())
    if key in SUPPORTED:
        return key
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"Unsupported day-count convention: {convention!r}")


def _is_leap(y: int) -> bool:
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def _days_30_360(d1: date, d2: date, european: bool) -> int:
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if european:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    else:
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 == 30:
            dd2 = 30
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def year_fraction(d1: date, d2: date, convention: str = "ACT/365F") -> float:
    """Year fraction between ``d1`` and ``d2`` (negative if d2 < d1)."""
    conv = normalize(convention)
    if d2 < d1:
        return -year_fraction(d2, d1, conv)
    if conv == "ACT/365F":
        return (d2 - d1).days / 365.0
    if conv == "ACT/360":
        return (d2 - d1).days / 360.0
    if conv == "30/360":
        return _days_30_360(d1, d2, european=False) / 360.0
    if conv == "30E/360":
        return _days_30_360(d1, d2, european=True) / 360.0
    # ACT/ACT ISDA
    if d1.year == d2.year:
        return (d2 - d1).days / (366.0 if _is_leap(d1.year) else 365.0)
    frac = (date(d1.year + 1, 1, 1) - d1).days / (366.0 if _is_leap(d1.year) else 365.0)
    frac += d2.year - d1.year - 1
    frac += (d2 - date(d2.year, 1, 1)).days / (366.0 if _is_leap(d2.year) else 365.0)
    return frac
