"""Portfolio / fund analytics: correlated NAV uncertainty, stale-mark NAV
dilution (Franklin Templeton 2020 / gated BDC problem) and volatility
laundering (stale marks hiding risk)."""
from __future__ import annotations

import numpy as np

from ..bondmath import dirty_price_from_spread


def _bond_cov(res, day: int, js: list) -> np.ndarray:
    """Correlation of bond log-spreads from the nearest P snapshot, rescaled
    to today's marginal variances."""
    P = res.nearest_P(day)
    K, N, M = res.space_shape
    n = P.shape[0]
    H = np.zeros((len(js), n))
    for r, j in enumerate(js):
        b = res.market.bonds[j]
        T = max((b.maturity - res.market.dates[day]).days / 365.0, 0.05)
        H[r, [0, 1 + res.sector_index[b.sector], 1 + K + res.issuer_index[b.issuer], 1 + K + N + j]] = 1.0
        H[r, n - 1] = np.log(T / 3.0)
    C = H @ P @ H.T
    sd = np.sqrt(np.maximum(np.diag(C), 1e-12))
    corr = C / np.outer(sd, sd)
    sd_now = np.sqrt(res.var[day, js])
    return corr * np.outer(sd_now, sd_now), corr


def portfolio_valuation(res, holdings: list, day: int, redemption_frac: float = 0.0,
                        carry=None) -> dict:
    """holdings: [{"isin", "face_cr", optional "reported_price"}]."""
    m = res.market
    d = m.dates[day]
    rows, js, grads = [], [], []
    for h in holdings:
        j = res.bond_index[h["isin"]]
        b = m.bonds[j]
        if b.maturity <= d:
            continue
        c = m.curves[day]
        acc = b.accrued(d)
        s = np.exp(res.mu[day, j])
        clean = dirty_price_from_spread(b, d, s / 1e4, c) - acc
        up = dirty_price_from_spread(b, d, s * np.exp(1e-4) / 1e4, c)
        dn = dirty_price_from_spread(b, d, s * np.exp(-1e-4) / 1e4, c)
        dP_dlog = (up - dn) / 2e-4                     # per 100 face
        face = float(h["face_cr"])
        value = face * clean / 100.0                   # INR crore (clean)
        reported = h.get("reported_price")
        if reported is None and carry is not None:
            ls = carry[day, j]
            reported = dirty_price_from_spread(b, d, np.exp(ls) / 1e4, c) - acc
        rows.append({"isin": b.isin, "issuer": b.issuer, "sector": b.sector, "face_cr": face,
                     "fair_clean": clean, "value_cr": value,
                     "reported_clean": reported,
                     "reported_value_cr": face * reported / 100.0 if reported is not None else None,
                     "log_spread_sd": float(np.sqrt(res.var[day, j]))})
        js.append(j)
        grads.append(face / 100.0 * dP_dlog)
    if not rows:
        return {"rows": [], "error": "no active holdings"}
    g = np.array(grads)
    cov, corr = _bond_cov(res, day, js)
    var_v = float(g @ cov @ g)
    sd_v = np.sqrt(max(var_v, 0))
    sd_indep = float(np.sqrt(np.sum(g ** 2 * np.diag(cov))))
    sd_comonotone = float(np.sum(np.abs(g) * np.sqrt(np.diag(cov))))
    k90 = res.level_idx(0.9)
    infl = float((res.q_hi[day, k90] - res.q_lo[day, k90]) / (2 * 1.6448536))
    V = sum(r["value_cr"] for r in rows)
    rep = [r["reported_value_cr"] for r in rows]
    out = {"date": d.isoformat(), "rows": rows, "fair_value_cr": V,
           "sd_cr": sd_v, "band90_cr": [V - 1.645 * infl * sd_v, V + 1.645 * infl * sd_v],
           "sd_if_independent_cr": sd_indep, "sd_if_perfectly_correlated_cr": sd_comonotone,
           "avg_pairwise_corr": float((corr.sum() - len(js)) / max(len(js) * (len(js) - 1), 1))}
    if all(v is not None for v in rep):
        R = sum(rep)
        gap = R - V
        out.update({"reported_value_cr": R, "nav_gap_cr": gap, "nav_gap_pct": 100 * gap / V,
                    "nav_gap_z": gap / max(sd_v, 1e-12),
                    "redemption_frac": redemption_frac,
                    "wealth_transfer_cr": redemption_frac * gap,
                    "transfer_note": ("Redeeming investors are paid at the reported NAV. If it exceeds fair "
                                      "value, remaining investors subsidise them by redemption% x gap.")})
    return out


def volatility_laundering(res, holdings: list, carry: np.ndarray, start: int | None = None) -> dict:
    m = res.market
    start = res.fit_end if start is None else start
    days = list(range(start, len(m.dates)))
    fair_v, stale_v, truth_v = [], [], []
    # stale book: carry the last *printed clean price* (what a lazy book does)
    last_px = {}
    by_day = {}
    for tr in m.trades:
        by_day.setdefault(tr.day, []).append(tr)
    for t in range(0, start):
        for tr in by_day.get(t, []):
            if tr.size_cr >= 1.0:
                last_px[res.bond_index[tr.isin]] = tr.clean_price
    for t in days:
        d, c = m.dates[t], m.curves[t]
        for tr in by_day.get(t, []):
            if tr.size_cr >= 1.0:   # lazy book ignores sub-marketable-lot prints
                last_px[res.bond_index[tr.isin]] = tr.clean_price
        f = s = tr = 0.0
        for h in holdings:
            j = res.bond_index[h["isin"]]
            b = m.bonds[j]
            if b.maturity <= d:
                continue
            acc = b.accrued(d)
            w = float(h["face_cr"]) / 100.0
            f += w * (dirty_price_from_spread(b, d, np.exp(res.mu[t, j]) / 1e4, c) - acc)
            if j in last_px:
                s += w * last_px[j]
            else:
                s += w * (dirty_price_from_spread(b, d, np.exp(carry[t, j]) / 1e4, c) - acc)
            if m.truth is not None:
                tr += w * (dirty_price_from_spread(b, d, np.exp(m.truth.log_spread[t, j]) / 1e4, c) - acc)
        fair_v.append(f)
        stale_v.append(s)
        truth_v.append(tr)

    def stats(v):
        v = np.array(v)
        r = np.diff(v) / v[:-1]
        w = v[::5]
        rw = np.diff(w) / w[:-1]
        peak = np.maximum.accumulate(v)
        return {"ann_vol_pct": float(np.std(r) * np.sqrt(250) * 100),
                "weekly_ann_vol_pct": float(np.std(rw) * np.sqrt(50) * 100),
                "max_daily_jump_pct": float(np.max(np.abs(r)) * 100),
                "max_drawdown_pct": float(np.min(v / peak - 1) * 100)}

    out = {"dates": [m.dates[t].isoformat() for t in days], "fair": fair_v, "stale": stale_v,
           "fair_stats": stats(fair_v), "stale_stats": stats(stale_v)}
    if m.truth is not None:
        out["truth"] = truth_v
        out["truth_stats"] = stats(truth_v)
        tv = np.array(truth_v)
        rt = np.diff(tv[::5])
        for key, arr in (("fair", np.array(fair_v)), ("stale", np.array(stale_v))):
            out[key + "_stats"]["tracking_rmse_cr"] = float(np.sqrt(np.mean((arr - tv) ** 2)))
            out[key + "_stats"]["weekly_corr_with_truth"] = float(np.corrcoef(rt, np.diff(arr[::5]))[0, 1])
    out["laundering_ratio"] = out["fair_stats"]["ann_vol_pct"] / max(out["stale_stats"]["ann_vol_pct"], 1e-9)
    return out
