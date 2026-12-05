"""Investor-facing tools built on the calibrated posterior.

* quote_check      - "Is this platform quote fair?" percentile of a quote in the
                     calibrated next-trade distribution, implied markup in Rs,
                     current-yield-vs-YTM trap detection.
* dispute_arbiter  - two funds mark the same bond 83.5 vs 97: where does each
                     mark sit in the posterior; which is defensible?
* exit_planner     - "If I sell now, what will I get? Should I wait?":
                     immediacy cost vs. price risk over a waiting horizon.
"""
from __future__ import annotations

import numpy as np

from ..bondmath import (dirty_price_from_spread, spread_from_dirty_price, yield_from_clean_price,
                        dirty_price_from_yield)


def _z_to_pct(res, day: int, z: float) -> float:
    """Piecewise-linear CDF from the day's conformal quantile multipliers."""
    pts = [(0.0, 0.5)]
    for k, lv in enumerate(res.levels):
        a = (1 - lv) / 2
        pts.append((float(res.q_lo[day, k]), a))
        pts.append((float(res.q_hi[day, k]), 1 - a))
    pts.sort()
    xs = np.array([p[0] for p in pts])
    ps = np.array([p[1] for p in pts])
    # enforce monotone
    ps = np.maximum.accumulate(ps)
    if z <= xs[0]:
        return float(ps[0] * np.exp(-(xs[0] - z)))  # tail decay
    if z >= xs[-1]:
        return float(1 - (1 - ps[-1]) * np.exp(-(z - xs[-1])))
    return float(np.interp(z, xs, ps))


def quote_check(res, isin: str, day: int, price: float | None = None, ytm: float | None = None,
                size_cr: float = 1.0, side: str = "buy") -> dict:
    j = res.bond_index[isin]
    b = res.market.bonds[j]
    d = res.market.dates[day]
    c = res.market.curves[day]
    acc = b.accrued(d)
    if price is None and ytm is None:
        raise ValueError("provide price or ytm")
    if price is None:
        price = dirty_price_from_yield(b, d, ytm) - acc
    if price <= 0:
        raise ValueError("price must be positive")
    q_ytm = yield_from_clean_price(b, d, price)
    s = spread_from_dirty_price(b, d, price + acc, c)
    ls = np.log(max(s, 1e-6) * 1e4)
    mu, var = res.mu[day, j], res.var[day, j]
    sd_trade = np.sqrt(var + res.R(size_cr))
    z = (ls - mu) / sd_trade
    pct_spread = _z_to_pct(res, day, z)           # P(print spread < quote spread)
    fair_clean = dirty_price_from_spread(b, d, np.exp(mu) / 1e4, c) - acc
    fair_ytm = yield_from_clean_price(b, d, fair_clean)
    diff = price - fair_clean                     # >0 : quote richer than fair
    side = side.lower()
    if side == "buy":
        unfavourable = 1 - pct_spread              # buyer hurt when spread is LOW (price high)
        cost_pts = diff
    else:
        unfavourable = pct_spread
        cost_pts = -diff
    if unfavourable > 0.95:
        verdict, tone = "UNFAIR - quote is in the worst 5% of plausible prints for your side", "bad"
    elif unfavourable > 0.80:
        verdict, tone = "EXPENSIVE - noticeably worse than fair for your side", "warn"
    elif unfavourable < 0.10:
        verdict, tone = "UNUSUALLY GOOD - check for credit news before trading", "info"
    else:
        verdict, tone = "FAIR - within the normal range of prints", "ok"
    cy = (b.coupon * 100 / price) if price > 0 else None
    out = {
        "isin": isin, "issuer": b.issuer, "date": d.isoformat(), "side": side, "size_cr": size_cr,
        "quote_clean": price, "quote_ytm": q_ytm, "quote_spread_bps": float(np.exp(ls)),
        "fair_clean": fair_clean, "fair_ytm": fair_ytm, "fair_spread_bps": float(np.exp(mu)),
        "z": float(z), "percentile_spread": pct_spread, "unfavourable_percentile": unfavourable,
        "cost_vs_fair_pts": cost_pts, "cost_per_lakh_rs": cost_pts * 1000.0,
        "yield_giveup_bps": (fair_ytm - q_ytm) * 1e4 if side == "buy" else (q_ytm - fair_ytm) * 1e4,
        "verdict": verdict, "tone": tone,
        "current_yield": cy,
        "yield_trap_bps": (cy - q_ytm) * 1e4 if cy is not None else None,
    }
    if cy is not None and abs(cy - q_ytm) * 1e4 > 25:
        out["yield_trap_note"] = (
            f"Current yield ({cy*100:.2f}%) differs from YTM ({q_ytm*100:.2f}%) by "
            f"{abs(cy - q_ytm)*1e4:.0f} bps. Platforms that headline current yield overstate/understate "
            "what you actually earn to maturity.")
    return out


def dispute_arbiter(res, isin: str, day: int, marks: list) -> dict:
    """marks: list of {"label": str, "price": float} (clean)."""
    j = res.bond_index[isin]
    b = res.market.bonds[j]
    d = res.market.dates[day]
    c = res.market.curves[day]
    acc = b.accrued(d)
    mu, sd = res.mu[day, j], np.sqrt(res.var[day, j])
    k90 = res.level_idx(0.9)
    lo90 = np.exp(mu + res.q_lo[day, k90] * sd) / 1e4
    hi90 = np.exp(mu + res.q_hi[day, k90] * sd) / 1e4
    p_lo = dirty_price_from_spread(b, d, hi90, c) - acc
    p_hi = dirty_price_from_spread(b, d, lo90, c) - acc
    fair = dirty_price_from_spread(b, d, np.exp(mu) / 1e4, c) - acc
    rows = []
    for mk in marks:
        p = float(mk["price"])
        s = spread_from_dirty_price(b, d, p + acc, c)
        z = (np.log(max(s, 1e-6) * 1e4) - mu) / sd
        pct = _z_to_pct(res, day, z)
        rows.append({"label": mk.get("label", "mark"), "price": p, "spread_bps": s * 1e4,
                     "z": float(z), "price_percentile": 1 - pct,
                     "inside_90": bool(p_lo <= p <= p_hi),
                     "distance_from_fair_pts": p - fair})
    gap = None
    if len(rows) >= 2:
        ps = sorted(r["price"] for r in rows)
        gap = {"max_gap_pts": ps[-1] - ps[0], "band_width_pts": p_hi - p_lo,
               "gap_vs_band": (ps[-1] - ps[0]) / max(p_hi - p_lo, 1e-9)}
    inside = [r["label"] for r in rows if r["inside_90"]]
    if not rows:
        verdict = "No marks supplied."
    elif len(inside) == len(rows):
        verdict = "All marks are statistically defensible; the disagreement is within model uncertainty."
    elif inside:
        verdict = f"Defensible: {', '.join(inside)}. Others sit outside the 90% fair-value band."
    else:
        verdict = "No submitted mark is inside the 90% fair-value band - all need re-justification."
    return {"isin": isin, "issuer": b.issuer, "date": d.isoformat(), "fair_clean": fair,
            "band90": [p_lo, p_hi], "marks": rows, "gap": gap, "verdict": verdict}


def trade_rate(res, j: int, day: int, lookback: int = 250) -> dict:
    d0 = max(0, day - lookback)
    n = sum(1 for r in res.records if r.j == j and r.valid and d0 < r.day <= day)
    exposure = day - d0 + 1
    a0, b0 = 0.5, 20.0  # weak Gamma prior: ~1 print / 40 business days
    lam = (a0 + n) / (b0 + exposure)
    return {"prints_lookback": n, "lookback_days": exposure, "rate_per_day": lam,
            "expected_days_to_next_print": 1 / lam}


def exit_planner(res, isin: str, day: int, size_cr: float = 1.0, risk_aversion: float = 0.5,
                 horizons=(0, 1, 2, 5, 10, 20, 40, 60)) -> dict:
    j = res.bond_index[isin]
    b = res.market.bonds[j]
    d = res.market.dates[day]
    c = res.market.curves[day]
    acc = b.accrued(d)
    mu, var = res.mu[day, j], res.var[day, j]
    rate = trade_rate(res, j, day)
    lam = rate["rate_per_day"]
    # immediacy discount: typical execution dispersion for this size + participation impact
    delta_now = 0.8 * np.sqrt(res.R(size_cr)) + 0.25 * min(size_cr / max(b.issue_size_cr, 1e-6), 1.0)
    q_iss = res.params.q_issuer * res.params.theta_q + res.params.q_market * res.params.theta_q + res.params.q_sector * res.params.theta_q
    fair = dirty_price_from_spread(b, d, np.exp(mu) / 1e4, c) - acc
    rows = []
    for h in horizons:
        p_natural = 1 - np.exp(-lam * h)
        delta = delta_now * ((1 - p_natural) + 0.35 * p_natural)
        exp_price = dirty_price_from_spread(b, d, np.exp(mu + delta) / 1e4, c) - acc
        sd_log = np.sqrt(var + h * q_iss)
        down = dirty_price_from_spread(b, d, np.exp(mu + delta + 1.645 * sd_log) / 1e4, c) - acc
        price_sd = (exp_price - down) / 1.645
        score = exp_price - risk_aversion * price_sd
        rows.append({"wait_days": h, "p_natural_buyer": p_natural, "expected_clean": exp_price,
                     "haircut_pts": fair - exp_price, "worst_5pct_clean": down,
                     "price_sd_pts": price_sd, "score": score})
    best = max(rows, key=lambda r: r["score"])
    proceeds_now = rows[0]["expected_clean"] * size_cr * 1e7 / 100
    return {"isin": isin, "issuer": b.issuer, "date": d.isoformat(), "size_cr": size_cr,
            "fair_clean": fair, "liquidity": rate, "immediacy_cost_logspread": delta_now,
            "plan": rows, "recommended_wait_days": best["wait_days"],
            "expected_proceeds_now_rs": proceeds_now,
            "note": "Wait only if the expected haircut saved exceeds the extra price risk at your risk aversion."}
