"""Bond instrument definition and cash-flow schedule generation."""
from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from typing import Optional

from .daycount import normalize, year_fraction

VALID_FREQ = (0, 1, 2, 4, 12)  # 0 = zero-coupon / bullet


def add_months(d: date, months: int) -> date:
    """Calendar month arithmetic with end-of-month clamping."""
    m = d.month - 1 + months
    y = d.year + m // 12
    m = m % 12 + 1
    last = calendar.monthrange(y, m)[1]
    return date(y, m, min(d.day, last))


@dataclass(frozen=True)
class Bond:
    """A plain-vanilla fixed-rate bond, optionally with call/put schedules.

    ``coupon`` is a decimal annual rate (0.0925 for 9.25%). Prices are quoted
    per 100 face. ``call_schedule``/``put_schedule`` are tuples of
    ``(exercise_date, exercise_price_per_100)``.
    """

    isin: str
    issuer: str
    coupon: float
    maturity: date
    issue_date: date
    frequency: int = 1
    daycount: str = "ACT/365F"
    sector: str = "Unknown"
    rating: str = "NR"
    issue_size_cr: float = 100.0  # issue size in INR crore
    redemption: float = 100.0
    call_schedule: tuple = field(default_factory=tuple)
    put_schedule: tuple = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.frequency not in VALID_FREQ:
            raise ValueError(f"frequency must be one of {VALID_FREQ}")
        if self.maturity <= self.issue_date:
            raise ValueError("maturity must be after issue date")
        if not (-0.01 <= self.coupon <= 1.0):
            raise ValueError("coupon must be a decimal rate in [-1%, 100%]")
        if self.redemption <= 0:
            raise ValueError("redemption must be positive")
        object.__setattr__(self, "daycount", normalize(self.daycount))
        if self.coupon == 0:
            object.__setattr__(self, "frequency", 0)

    # ------------------------------------------------------------------
    def coupon_dates(self) -> tuple:
        return _coupon_dates(self.maturity, self.issue_date, self.frequency)

    def cash_flows(self, settle: date, workout: Optional[date] = None,
                   workout_price: Optional[float] = None) -> list:
        """Future cash flows strictly after ``settle``.

        If ``workout`` is given (a call/put date), the bond is assumed to be
        redeemed at ``workout_price`` on that date.
        """
        end = workout or self.maturity
        redemption = self.redemption if workout is None else float(workout_price)
        flows = []
        if self.frequency == 0:
            if end > settle:
                flows.append((end, redemption))
            return flows
        dates = self.coupon_dates()
        prev = self.issue_date
        for d in dates:
            if d > end:
                break
            if d > settle:
                flows.append((d, self._coupon_amount(prev, d)))
            prev = d
        if end > settle:
            if flows and flows[-1][0] == end:
                flows[-1] = (end, flows[-1][1] + redemption)
            else:
                # workout between coupon dates: pay accrued coupon + redemption
                acc = self._coupon_amount(prev, end, partial=True) if end != prev else 0.0
                flows.append((end, acc + redemption))
        return flows

    def _coupon_amount(self, start: date, end: date, partial: bool = False) -> float:
        regular_len = 12 // self.frequency
        regular_start = add_months(end, -regular_len)
        if not partial and start <= regular_start:
            return 100.0 * self.coupon / self.frequency
        # stub / partial period: prorate by day count
        return 100.0 * self.coupon * year_fraction(start, end, self.daycount)

    def previous_coupon(self, settle: date) -> date:
        prev = self.issue_date
        for d in self.coupon_dates():
            if d > settle:
                break
            prev = d
        return prev

    def next_coupon(self, settle: date) -> Optional[date]:
        for d in self.coupon_dates():
            if d > settle:
                return d
        return None

    def accrued(self, settle: date) -> float:
        """Accrued interest per 100 face at ``settle``."""
        if self.frequency == 0 or settle >= self.maturity or settle <= self.issue_date:
            return 0.0
        prev = self.previous_coupon(settle)
        nxt = self.next_coupon(settle)
        if nxt is None:
            return 0.0
        full = self._coupon_amount(prev, nxt)
        period = (nxt - prev).days
        if self.daycount == "ACT/ACT" or period <= 0:
            return full * (settle - prev).days / max(period, 1)
        acc = 100.0 * self.coupon * year_fraction(prev, settle, self.daycount)
        return min(acc, full)

    def years_to_maturity(self, settle: date) -> float:
        return max(0.0, (self.maturity - settle).days / 365.0)


@lru_cache(maxsize=4096)
def _coupon_dates(maturity: date, issue_date: date, frequency: int) -> tuple:
    if frequency == 0:
        return (maturity,)
    step = 12 // frequency
    out = []
    k = 0
    while True:
        d = add_months(maturity, -step * k)
        if d <= issue_date:
            break
        out.append(d)
        k += 1
    return tuple(sorted(out))
