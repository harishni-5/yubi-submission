"""Evidence attribution: *why* did the mark move?

The Kalman mean is linear in observations, so each print's update dx moves
bond j's log-spread mark by exactly H_j . dx at the time of the print. We
group those first-order contributions by relationship to the target bond:

    own bond  |  same issuer, other bonds  |  sector peers  |  rest of market
    agency rating actions  |  drift (tenor roll-down, regime-break re-weighting)

This answers the auditor's question that fair-value committees and private
credit funds struggle with ("two managers, same loan, different marks"):
which evidence, and how much of it, sits behind this number.
"""
from __future__ import annotations

import numpy as np


def _h(res, j: int, day: int):
    K, N, M = res.space_shape
    b = res.market.bonds[j]
    T = max((b.maturity - res.market.dates[day]).days / 365.0, 0.05)
    idx = [0, 1 + res.sector_index[b.sector], 1 + K + res.issuer_index[b.issuer], 1 + K + N + j, 1 + K + N + M]
    coef = np.array([1.0, 1.0, 1.0, 1.0, np.log(T / 3.0)])
    return idx, coef


def evidence_waterfall(res, isin: str, day: int, window: int = 60, top: int = 8) -> dict:
    j = res.bond_index[isin]
    b = res.market.bonds[j]
    d0 = max(0, day - window)
    groups = {"own_bond": 0.0, "same_issuer": 0.0, "sector_peers": 0.0, "market": 0.0}
    items = []
    tpos = res._trade_pos
    for t, tid, jj, dx in res.ledger:
        if t <= d0 or t > day:
            continue
        idx, coef = _h(res, j, t)
        dmu = float(coef @ dx[idx])
        if abs(dmu) < 1e-7:
            continue
        ob = res.market.bonds[jj]
        if jj == j:
            g = "own_bond"
        elif ob.issuer == b.issuer:
            g = "same_issuer"
        elif ob.sector == b.sector:
            g = "sector_peers"
        else:
            g = "market"
        groups[g] += dmu
        tr = res.market.trades[tpos[tid]]
        items.append({"date": res.market.dates[t].isoformat(), "isin": ob.isin, "issuer": ob.issuer,
                      "relation": g, "size_cr": tr.size_cr, "price": tr.clean_price,
                      "impact_logspread": dmu})
    total = float(res.mu[day, j] - res.mu[d0, j])
    explained = sum(groups.values())
    base = float(np.exp(res.mu[d0, j]))
    # convert to bps contributions (multiplicative path, linearised at the start level)
    to_bps = lambda v: base * v
    items.sort(key=lambda r: -abs(r["impact_logspread"]))
    for it in items:
        it["impact_bps"] = to_bps(it["impact_logspread"])
    return {
        "isin": isin, "from": res.market.dates[d0].isoformat(), "to": res.market.dates[day].isoformat(),
        "start_spread_bps": base, "end_spread_bps": float(np.exp(res.mu[day, j])),
        "contributions_bps": {k: to_bps(v) for k, v in groups.items()},
        # residual = rating actions, tenor roll-down, regime-break re-weighting, non-linearity
        "other_bps": float(np.exp(res.mu[day, j]) - base) - sum(to_bps(v) for v in groups.values()),
        "total_bps": float(np.exp(res.mu[day, j]) - base),
        "top_evidence": items[:top],
        "n_prints": len(items),
        "window_days": window,
    }
