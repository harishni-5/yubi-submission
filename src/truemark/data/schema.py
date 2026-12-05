"""Core data records shared by the simulator, loaders and the engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import numpy as np

from ..bondmath import Bond, NelsonSiegel

# Rating scale, best -> worst. Index = "notch".
RATING_SCALE = (
    "AAA", "AA+", "AA", "AA-", "A+", "A", "A-",
    "BBB+", "BBB", "BBB-", "BB+", "BB", "B", "C", "D",
)
NOTCH = {r: i for i, r in enumerate(RATING_SCALE)}


def rating_notch(r: str) -> int:
    r = r.strip().upper()
    for prefix in ("CRISIL", "ICRA", "CARE", "IND", "BWR", "ACUITE", "INFOMERICS"):
        if r.startswith(prefix):
            r = r[len(prefix):].strip()
    r = r.replace("(CE)", "").replace("(SO)", "").strip()
    if r not in NOTCH:
        raise ValueError(f"Unknown rating {r!r}")
    return NOTCH[r]


def notch_to_rating(n: float) -> str:
    i = int(round(min(max(n, 0), len(RATING_SCALE) - 1)))
    return RATING_SCALE[i]


@dataclass(frozen=True)
class Trade:
    trade_id: int
    day: int                 # index into MarketData.dates
    isin: str
    clean_price: float
    ytm: float
    size_cr: float           # traded face value, INR crore
    # Ground-truth label, only known in simulation. Never read by the engine.
    injected_outlier: bool = False


@dataclass(frozen=True)
class RatingAction:
    day: int
    issuer: str
    rating: str
    agency: str = "AGENCY"


@dataclass
class GroundTruth:
    """Simulation-only latent truth (true log-spreads), for evaluation."""
    log_spread: np.ndarray            # (n_days, n_bonds)
    issuer_log_spread: np.ndarray     # (n_days, n_issuers) at 3y reference tenor
    distressed_issuers: list = field(default_factory=list)
    stress_sector: Optional[str] = None
    stress_day: Optional[int] = None


@dataclass
class MarketData:
    dates: list                       # list[date], business days
    bonds: list                       # list[Bond]
    curves: list                      # list[NelsonSiegel], one per date
    trades: list                      # list[Trade], sorted by (day, trade_id)
    ratings: list                     # list[RatingAction], sorted by day
    truth: Optional[GroundTruth] = None
    name: str = "market"
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.validate()

    # --------------------------------------------------------------
    def validate(self) -> None:
        if len(self.dates) != len(self.curves):
            raise ValueError("one curve per date required")
        if any(b >= a for a, b in zip(self.dates[1:], self.dates[:-1])):
            raise ValueError("dates must be strictly increasing")
        isins = [b.isin for b in self.bonds]
        if len(set(isins)) != len(isins):
            raise ValueError("duplicate ISIN in bond universe")
        known = set(isins)
        last = (-1, -1)
        for t in self.trades:
            if t.isin not in known:
                raise ValueError(f"trade {t.trade_id} references unknown ISIN {t.isin}")
            if not (0 <= t.day < len(self.dates)):
                raise ValueError(f"trade {t.trade_id} day out of range")
            if not (np.isfinite(t.clean_price) and t.clean_price > 0):
                raise ValueError(f"trade {t.trade_id} has invalid price")
            if not (t.size_cr > 0):
                raise ValueError(f"trade {t.trade_id} has non-positive size")
            if (t.day, t.trade_id) < last:
                raise ValueError("trades must be sorted by (day, trade_id)")
            last = (t.day, t.trade_id)
        issuers = {b.issuer for b in self.bonds}
        for r in self.ratings:
            if r.issuer not in issuers:
                raise ValueError(f"rating action for unknown issuer {r.issuer}")
            rating_notch(r.rating)

    @property
    def issuers(self) -> list:
        seen, out = set(), []
        for b in self.bonds:
            if b.issuer not in seen:
                seen.add(b.issuer)
                out.append(b.issuer)
        return out

    @property
    def sectors(self) -> list:
        seen, out = set(), []
        for b in self.bonds:
            if b.sector not in seen:
                seen.add(b.sector)
                out.append(b.sector)
        return out

    def day_index(self, d: date) -> int:
        """Index of the last business day <= d."""
        import bisect
        i = bisect.bisect_right(self.dates, d) - 1
        if i < 0:
            raise ValueError("date before market history")
        return i
