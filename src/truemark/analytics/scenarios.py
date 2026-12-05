"""Scenario tools: stress tests, new-issue (term-sheet) pricing, and Bayesian
"what-if" updates from soft evidence such as news headlines.

All three reuse the filter's posterior instead of ad-hoc bumps, so outputs
come with calibrated intervals, not just point shocks.
"""
from __future__ import annotations

from datetime import date

import numpy as np
from scipy.optimize import brentq

from ..bondmath import Bond, dirty_price_from_spread, price_spread_interval, risk_measures
from ..data.schema import rating_notch


def _price(b, d, ls, c):
    return dirty_price_from_spread(b, d, np.exp(ls) / 1e4, c) - b.accrued(d)


def stress_test(res, isin: str, day: int, rate_shift_bp: float = 0.0, sector_shock_pct: float = 0.0,
                issuer_notches: int = 0, market_shock_pct: float = 0.0) -> dict:
    j = res.bond_index[isin]
    b = res.market.bonds[j]
    d = res.market.dates[day]
    c0 = res.market.curves[day]
    c1 = c0.shifted(rate_shift_bp)
    mu, sd = res.mu[day, j], np.sqrt(res.var[day, j])
    dlog = np.log1p(sector_shock_pct / 100) + np.log1p(market_shock_pct / 100) + res.prior.b_notch * issuer_notches
    k = res.level_idx(0.9)
    base = _price(b, d, mu, c0)
    mu1 = mu + dlog
    stressed = _price(b, d, mu1, c1)
    lo, hi = price_spread_interval(b, d, np.exp(mu1 + res.q_lo[day, k] * sd) / 1e4,
                                   np.exp(mu1 + res.q_hi[day, k] * sd) / 1e4, c1)
    rm = risk_measures(b, d, np.exp(mu) / 1e4, c0)
    approx = -rm.modified_duration * rate_shift_bp / 1e4 * rm.dirty \
             - rm.spread_duration * (np.exp(mu1) - np.exp(mu)) / 1e4 * rm.dirty
    return {"isin": isin, "issuer": b.issuer, "date": d.isoformat(),
            "scenario": {"rate_shift_bp": rate_shift_bp, "sector_shock_pct": sector_shock_pct,
                         "issuer_notches": issuer_notches, "market_shock_pct": market_shock_pct},
            "base_clean": base, "stressed_clean": stressed, "pnl_pts": stressed - base,
            "stressed_band90": [lo, hi], "base_spread_bps": float(np.exp(mu)),
            "stressed_spread_bps": float(np.exp(mu1)),
            "duration_approx_pnl_pts": float(approx),
            "convexity_error_pts": float((stressed - base) - approx)}


def price_new_bond(res, day: int, bond: Bond, issuer: str | None = None, sector: str | None = None,
                   rating: str | None = None) -> dict:
    """Price a bond with no trading history (new issue / term sheet).

    Evidence used, in order of availability: issuer state > sector state +
    rating prior > market state + rating prior. Variance accounts for every
    unknown component, so a brand-new issuer gets an honestly wide band.
    """
    K, N, M = res.space_shape
    x = res.x_hist[day].astype(float)
    P = res.nearest_P(day)
    p = res.params
    d = res.market.dates[day]
    c = res.market.curves[day]
    T = max((bond.maturity - d).days / 365.0, 0.05)
    lt = np.log(T / 3.0)
    n = P.shape[0]
    h = np.zeros(n)
    h[0] = 1.0
    h[n - 1] = lt
    extra_mean, extra_var = 0.0, p.p_bond
    evidence = "market + rating prior"
    if issuer and issuer in res.issuer_index:
        i = res.issuer_index[issuer]
        bsec = next(bb.sector for bb in res.market.bonds if bb.issuer == issuer)
        h[1 + res.sector_index[bsec]] = 1.0
        h[1 + K + i] = 1.0
        evidence = f"issuer curve of {issuer}"
    else:
        notch = rating_notch(rating) if rating else 7
        extra_mean += res.prior.b_notch * notch
        extra_var += p.p_issuer
        if sector and sector in res.sector_index:
            h[1 + res.sector_index[sector]] = 1.0
            evidence = f"{sector} sector + {rating or 'unrated'} rating prior"
        else:
            extra_var += p.p_sector
    mu = float(h @ x) + extra_mean
    var = float(h @ P @ h) + extra_var
    sd = np.sqrt(var)
    acc = bond.accrued(d)
    clean = _price(bond, d, mu, c)
    bands = {}
    for lv in (0.5, 0.9, 0.99):
        k = res.level_idx(lv)
        lo, hi = price_spread_interval(bond, d, np.exp(mu + res.q_lo[day, k] * sd) / 1e4,
                                       np.exp(mu + res.q_hi[day, k] * sd) / 1e4, c)
        bands[str(int(lv * 100))] = [lo, hi]
    # fair coupon: the coupon at which the bond would price at par today
    fair_coupon = None
    try:
        def g(cpn):
            bb = Bond(bond.isin, bond.issuer, cpn, bond.maturity, min(bond.issue_date, d), bond.frequency,
                      bond.daycount)
            return dirty_price_from_spread(bb, d, np.exp(mu) / 1e4, c) - bb.accrued(d) - 100.0
        fair_coupon = brentq(g, 0.0, 0.6)
    except Exception:
        pass
    rm = risk_measures(bond, d, np.exp(mu) / 1e4, c)
    return {"date": d.isoformat(), "evidence": evidence, "spread_bps": float(np.exp(mu)),
            "log_spread_sd": sd, "clean_price": clean, "accrued": acc, "bands": bands,
            "fair_coupon_at_par": fair_coupon, "risk": rm.to_dict()}


SEVERITY_TO_LOG = {0: 0.0, 1: 0.10, 2: 0.30, 3: 0.80}
CONTAGION_SHARE = {0: 0.0, 1: 0.0, 2: 0.05, 3: 0.15}


def news_what_if(res, day: int, issuer: str, direction: int, severity: int, confidence: float) -> dict:
    """Treat a headline as an *intervention* (jump) in the issuer's latent credit state.

    Classic Kalman intervention analysis (Harvey, 1989): the issuer state jumps by
        J ~ N(confidence * shift,  shift^2 * (confidence*(1-confidence) + 0.25))
    with shift = direction * size(severity). Confident, severe news moves the mark a lot;
    doubtful news moves it little but *widens the band* - the honest response to rumours.
    Severe events (IL&FS-type) also spill over to the sector factor (contagion share).
    """
    K, N, M = res.space_shape
    x = res.x_hist[day].astype(float).copy()
    P = res.nearest_P(day).copy()
    i = res.issuer_index[issuer]
    bsec = next(bb.sector for bb in res.market.bonds if bb.issuer == issuer)
    k_sec = res.sector_index[bsec]
    shift = direction * SEVERITY_TO_LOG.get(int(severity), 0.3)
    conf = float(np.clip(confidence, 0.05, 1.0))
    jump_mean = conf * shift
    jump_var = shift ** 2 * (conf * (1 - conf) + 0.25)
    x1, P1 = x.copy(), P.copy()
    x1[1 + K + i] += jump_mean
    P1[1 + K + i, 1 + K + i] += jump_var
    spill = CONTAGION_SHARE.get(int(severity), 0.0) * jump_mean
    x1[1 + k_sec] += spill
    P1[1 + k_sec, 1 + k_sec] += (CONTAGION_SHARE.get(int(severity), 0.0) * shift) ** 2 * 0.25
    n = P.shape[0]
    d = res.market.dates[day]
    c = res.market.curves[day]
    affected = []
    for j, b in enumerate(res.market.bonds):
        if b.maturity <= d or (b.issuer != issuer and b.sector != bsec):
            continue
        T = max((b.maturity - d).days / 365.0, 0.05)
        hb = np.zeros(n)
        hb[[0, 1 + res.sector_index[b.sector], 1 + K + res.issuer_index[b.issuer], 1 + K + N + j]] = 1.0
        hb[n - 1] = np.log(T / 3.0)
        m0, m1 = float(hb @ x), float(hb @ x1)
        s0 = float(np.sqrt(max(hb @ P @ hb, 1e-12)))
        s1 = float(np.sqrt(max(hb @ P1 @ hb, 1e-12)))
        before, after = _price(b, d, m0, c), _price(b, d, m1, c)
        if b.issuer != issuer and abs(after - before) < 0.005:
            continue
        k = res.level_idx(0.9)
        lo, hi = price_spread_interval(b, d, np.exp(m1 + res.q_lo[day, k] * s1) / 1e4,
                                       np.exp(m1 + res.q_hi[day, k] * s1) / 1e4, c)
        lo0, hi0 = price_spread_interval(b, d, np.exp(m0 + res.q_lo[day, k] * s0) / 1e4,
                                         np.exp(m0 + res.q_hi[day, k] * s0) / 1e4, c)
        affected.append({"isin": b.isin, "issuer": b.issuer, "same_issuer": b.issuer == issuer,
                         "before_clean": before, "after_clean": after, "change_pts": after - before,
                         "before_band90": [lo0, hi0], "after_band90": [lo, hi]})
    affected.sort(key=lambda r: (not r["same_issuer"], r["change_pts"]))
    return {"issuer": issuer, "date": d.isoformat(), "assumed_shift_log": shift,
            "jump_mean_log": jump_mean, "jump_sd_log": float(np.sqrt(jump_var)),
            "sector_spillover_log": spill, "affected": affected}
