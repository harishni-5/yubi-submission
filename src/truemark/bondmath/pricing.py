"""Deterministic bond pricing: price <-> yield <-> spread, risk measures.

Conventions
-----------
* ``xirr``  : P_dirty = sum CF_k / (1+y)^(d_k/365). This is the SEBI/FIMMDA
  convention used for Indian corporate bonds and the TrueMark default.
* ``street``: P_dirty = sum CF_k / (1+y/f)^(f * t_k) with t_k in ACT/365 years.

Spread pricing (z-spread over the risk-free zero curve, annual compounding):
  P_dirty(s) = sum CF_k / (1 + z(t_k) + s)^(t_k)

Embedded options are handled with the market-standard *workout* convention:
issuer calls -> price-to-worst (min over workout dates); investor puts ->
price-to-best (max). Both preserve strict monotonicity in yield/spread, which
is the property the uncertainty layer relies on (see invariants).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

import numpy as np
from scipy.optimize import brentq

from .curve import NelsonSiegel
from .instrument import Bond

Y_LO, Y_HI = -0.5, 5.0      # yield search bracket
S_LO, S_HI = -0.05, 5.0     # spread search bracket (decimal)


def _flows_array(bond: Bond, settle: date, workout=None, workout_price=None):
    cfs = bond.cash_flows(settle, workout, workout_price)
    if not cfs:
        return np.zeros(0), np.zeros(0)
    t = np.array([(d - settle).days / 365.0 for d, _ in cfs])
    a = np.array([amt for _, amt in cfs])
    return t, a


def _workouts(bond: Bond, settle: date):
    """Yield (workout_date, price, kind) candidates. kind: 'mat'|'call'|'put'."""
    out = [(None, None, "mat")]
    for d, p in bond.call_schedule:
        if d > settle and d < bond.maturity:
            out.append((d, p, "call"))
    for d, p in bond.put_schedule:
        if d > settle and d < bond.maturity:
            out.append((d, p, "put"))
    return out


def _combine(bond: Bond, settle: date, pv_fn):
    cands = _workouts(bond, settle)
    base = pv_fn(*_flows_array(bond, settle))
    calls = [pv_fn(*_flows_array(bond, settle, d, p)) for d, p, k in cands if k == "call"]
    puts = [pv_fn(*_flows_array(bond, settle, d, p)) for d, p, k in cands if k == "put"]
    v = base
    if puts:
        v = max([v] + puts)
    if calls:
        v = min([v] + calls)
    return v


# ---------------------------------------------------------------- yields
def _period_exponents(bond: Bond, settle: date, t: np.ndarray) -> np.ndarray:
    """ICMA street convention: number of coupon periods (fractional first period
    w = days(settle->next)/days(prev->next), then w+1, w+2, ...) to each flow.
    Off-cycle workout dates are interpolated within their coupon period."""
    sched = (bond.issue_date,) + bond.coupon_dates()
    import bisect
    flow_dates = [settle + timedelta(days=int(round(x * 365.0))) for x in t]
    out = np.empty(len(flow_dates))
    k0 = bisect.bisect_right(sched, settle)          # index of next coupon date
    k0 = min(max(k0, 1), len(sched) - 1)
    p, n = sched[k0 - 1], sched[k0]
    w = (n - settle).days / max((n - p).days, 1)
    for i, d in enumerate(flow_dates):
        k = bisect.bisect_left(sched, d)
        k = min(max(k, 1), len(sched) - 1)
        a, b = sched[k - 1], sched[k]
        frac = (d - a).days / max((b - a).days, 1)  # 1.0 exactly on a coupon date
        out[i] = w + (k - 1 - k0) + frac
    return out


def dirty_price_from_yield(bond: Bond, settle: date, y: float, convention: str = "xirr") -> float:
    f = max(bond.frequency, 1)

    def pv(t, a):
        if t.size == 0:
            return 0.0
        if convention == "xirr" or bond.frequency == 0:
            return float(np.sum(a * (1.0 + y) ** (-t)))
        return float(np.sum(a * (1.0 + y / f) ** (-_period_exponents(bond, settle, t))))

    return _combine(bond, settle, pv)


def clean_price_from_yield(bond: Bond, settle: date, y: float, convention: str = "xirr") -> float:
    return dirty_price_from_yield(bond, settle, y, convention) - bond.accrued(settle)


def yield_from_dirty_price(bond: Bond, settle: date, dirty: float, convention: str = "xirr") -> float:
    if dirty <= 0:
        raise ValueError("price must be positive")
    g = lambda y: dirty_price_from_yield(bond, settle, y, convention) - dirty
    lo, hi = g(Y_LO), g(Y_HI)
    if lo * hi > 0:
        raise ValueError(f"price {dirty:.4f} outside solvable range")
    return brentq(g, Y_LO, Y_HI, xtol=1e-14, rtol=1e-14, maxiter=200)


def yield_from_clean_price(bond: Bond, settle: date, clean: float, convention: str = "xirr") -> float:
    return yield_from_dirty_price(bond, settle, clean + bond.accrued(settle), convention)


# ---------------------------------------------------------------- spreads
def dirty_price_from_spread(bond: Bond, settle: date, s: float, curve: NelsonSiegel) -> float:
    def pv(t, a):
        if t.size == 0:
            return 0.0
        z = curve.zero(t)
        return float(np.sum(a * (1.0 + z + s) ** (-t)))

    return _combine(bond, settle, pv)


def spread_from_dirty_price(bond: Bond, settle: date, dirty: float, curve: NelsonSiegel) -> float:
    if dirty <= 0:
        raise ValueError("price must be positive")
    g = lambda s: dirty_price_from_spread(bond, settle, s, curve) - dirty
    lo, hi = g(S_LO), g(S_HI)
    if lo * hi > 0:
        raise ValueError(f"price {dirty:.4f} outside solvable spread range")
    return brentq(g, S_LO, S_HI, xtol=1e-14, rtol=1e-14, maxiter=200)


def spread_from_yield(bond: Bond, settle: date, y: float, curve: NelsonSiegel) -> float:
    return spread_from_dirty_price(bond, settle, dirty_price_from_yield(bond, settle, y), curve)


def yield_from_spread(bond: Bond, settle: date, s: float, curve: NelsonSiegel) -> float:
    return yield_from_dirty_price(bond, settle, dirty_price_from_spread(bond, settle, s, curve))


# ---------------------------------------------------------------- risk
@dataclass
class RiskMeasures:
    dirty: float
    clean: float
    accrued: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float           # price change per 100 face for 1bp yield move
    cs01: float           # price change per 100 face for 1bp spread move
    spread_duration: float

    def to_dict(self) -> dict:
        return {k: float(v) for k, v in self.__dict__.items()}


def risk_measures(bond: Bond, settle: date, spread: float, curve: NelsonSiegel) -> RiskMeasures:
    h = 1e-4
    p0 = dirty_price_from_spread(bond, settle, spread, curve)
    y = yield_from_dirty_price(bond, settle, p0)
    pu = dirty_price_from_yield(bond, settle, y + h)
    pd = dirty_price_from_yield(bond, settle, y - h)
    mod = (pd - pu) / (2 * h * p0)
    conv = (pu + pd - 2 * p0) / (h * h * p0)
    t, a = _flows_array(bond, settle)
    if t.size:
        w = a * (1 + y) ** (-t)
        mac = float(np.sum(w * t) / np.sum(w))
    else:
        mac = 0.0
    su = dirty_price_from_spread(bond, settle, spread + h, curve)
    sd = dirty_price_from_spread(bond, settle, spread - h, curve)
    cs01 = (sd - su) / 2.0
    acc = bond.accrued(settle)
    return RiskMeasures(
        dirty=p0, clean=p0 - acc, accrued=acc, ytm=y,
        macaulay_duration=mac, modified_duration=mod, convexity=conv,
        dv01=(pd - pu) / 2.0, cs01=cs01, spread_duration=cs01 / (p0 * 1e-4) if p0 else 0.0,
    )


def price_spread_interval(bond: Bond, settle: date, s_lo: float, s_hi: float,
                          curve: NelsonSiegel) -> tuple:
    """Map a spread interval to a *clean* price interval.

    Price is strictly decreasing in spread, so the quantile map is exact:
    lower price <- upper spread, upper price <- lower spread.
    """
    if s_lo > s_hi:
        raise ValueError("s_lo must be <= s_hi")
    acc = bond.accrued(settle)
    p_hi = dirty_price_from_spread(bond, settle, s_lo, curve) - acc
    p_lo = dirty_price_from_spread(bond, settle, s_hi, curve) - acc
    return p_lo, p_hi


def cashflow_table(bond: Bond, settle: date, spread: Optional[float], curve: NelsonSiegel) -> list:
    rows = []
    for d, amt in bond.cash_flows(settle):
        t = (d - settle).days / 365.0
        row = {"date": d.isoformat(), "amount": round(amt, 6), "t": round(t, 6)}
        if spread is not None:
            z = float(curve.zero(t))
            df = (1 + z + spread) ** (-t)
            row.update({"zero": z, "df": df, "pv": amt * df})
        rows.append(row)
    return rows
