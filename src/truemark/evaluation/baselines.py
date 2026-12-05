"""Industry-practice baselines TrueMark is benchmarked against.

All baselines are causal: the prediction for a print on day t uses only
prints strictly before it (same-day earlier prints included, like the engine).

* LastTrade  - "stale mark": carry the bond's last traded spread forward.
               What most retail platforms and many fund books effectively do.
* Matrix     - SEBI-waterfall style matrix pricing: last own trade adjusted by
               the move in its (sector, rating) bucket benchmark; non-traded
               bonds take the bucket benchmark. Sub-marketable-lot prints
               (< 1 cr) are ignored, mirroring the outlier rules of
               valuation agencies.
* GBMQuantile- gradient-boosted quantile regression (sklearn HGB) on
               cross-sectional + recency features; 5/50/95% quantiles.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from ..data.schema import MarketData, rating_notch

LOG_TENOR_FLOOR = 0.05


def _ratings_timeline(market: MarketData):
    """(T, issuer) -> notch in force, as dict-of-arrays."""
    T = len(market.dates)
    cur = {}
    out = {iss: np.full(T, 7, dtype=int) for iss in market.issuers}
    acts = sorted(market.ratings, key=lambda r: r.day)
    ai = 0
    for t in range(T):
        while ai < len(acts) and acts[ai].day <= t:
            cur[acts[ai].issuer] = rating_notch(acts[ai].rating)
            ai += 1
        for iss, n in cur.items():
            out[iss][t] = n
    return out


def build_features(market: MarketData, obs: list, prior) -> dict:
    """Causal per-trade predictions for LastTrade & Matrix + GBM features."""
    idx = {b.isin: j for j, b in enumerate(market.bonds)}
    rt = _ratings_timeline(market)
    last_own = {}                       # j -> (day, log_spread)
    last_iss = {}                       # issuer -> (day, log_spread @3y-adjusted)
    bucket_hist = defaultdict(lambda: deque(maxlen=12))   # (sector, notch) -> recent (day, ls3y)
    sector_hist = defaultdict(lambda: deque(maxlen=20))
    mkt_hist = deque(maxlen=40)
    rows = []
    for pos, (tr, y) in enumerate(zip(market.trades, obs)):
        if y is None:
            rows.append(None)
            continue
        j = idx[tr.isin]
        b = market.bonds[j]
        t = tr.day
        T_ = max((b.maturity - market.dates[t]).days / 365.0, LOG_TENOR_FLOOR)
        term = prior.b_term * np.log(T_ / 3.0)
        notch = int(rt[b.issuer][t])
        key = (b.sector, notch)

        def bucket_level():
            h = bucket_hist.get(key)
            if h:
                return float(np.median([v for _, v in h]))
            nb = [v for (s, nn), hh in bucket_hist.items() if nn == notch for _, v in hh]
            if nb:
                return float(np.median(nb))
            return prior.level(notch)

        bl = bucket_level()
        # --- LastTrade
        if j in last_own:
            lt = last_own[j][1]
        else:
            lt = bl + term
        # --- Matrix
        if j in last_own:
            d0, ls0, bl0 = last_own[j][0], last_own[j][1], last_own[j][2]
            mx = ls0 + (bl - bl0)
        else:
            mx = bl + term
        sec_med = float(np.median([v for _, v in sector_hist[b.sector]])) if sector_hist[b.sector] else np.nan
        mkt_med = float(np.median([v for _, v in mkt_hist])) if mkt_hist else np.nan
        feats = [
            notch, market.sectors.index(b.sector), np.log(T_), np.log(b.issue_size_cr),
            last_own[j][1] if j in last_own else np.nan,
            (t - last_own[j][0]) if j in last_own else np.nan,
            last_iss[b.issuer][1] + term if b.issuer in last_iss else np.nan,
            sec_med, mkt_med, np.log(tr.size_cr), bl + term,
        ]
        rows.append({"pos": pos, "j": j, "day": t, "y": y, "last": lt, "matrix": mx, "feats": feats,
                     "stale": (t - last_own[j][0]) if j in last_own else None})
        # ---- update histories (after prediction => causal)
        y3 = y - term
        if tr.size_cr >= 1.0:  # matrix/benchmarks ignore sub-marketable-lot prints
            bucket_hist[key].append((t, y3))
            sector_hist[b.sector].append((t, y3))
            mkt_hist.append((t, y3))
        last_own[j] = (t, y, bucket_level())
        last_iss[b.issuer] = (t, y3)
    return {"rows": rows}


def gbm_quantiles(rows: list, fit_end: int, seed: int = 0) -> dict:
    train = [r for r in rows if r is not None and r["day"] < fit_end]
    test = [r for r in rows if r is not None and r["day"] >= fit_end]
    if len(train) < 30 or not test:
        return {}
    Xtr = np.array([r["feats"] for r in train], dtype=float)
    ytr = np.array([r["y"] for r in train])
    Xte = np.array([r["feats"] for r in test], dtype=float)
    out = {}
    for q in (0.05, 0.5, 0.95):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=200, learning_rate=0.05,
                                          max_leaf_nodes=15, min_samples_leaf=10, random_state=seed)
        m.fit(Xtr, ytr)
        out[q] = m.predict(Xte)
    return {r["pos"]: (out[0.05][k], out[0.5][k], out[0.95][k]) for k, r in enumerate(test)}


def carry_marks(market: MarketData, obs: list, prior) -> np.ndarray:
    """Daily stale 'last-trade' marks (log spread) for every bond (T, M)."""
    T, M = len(market.dates), len(market.bonds)
    idx = {b.isin: j for j, b in enumerate(market.bonds)}
    rt = _ratings_timeline(market)
    out = np.full((T, M), np.nan)
    last = np.full(M, np.nan)
    by_day = defaultdict(list)
    for tr, y in zip(market.trades, obs):
        if y is not None:
            by_day[tr.day].append((idx[tr.isin], y))
    for t in range(T):
        for j, y in by_day.get(t, []):
            last[j] = y
        for j, b in enumerate(market.bonds):
            if np.isnan(last[j]):
                T_ = max((b.maturity - market.dates[t]).days / 365.0, LOG_TENOR_FLOOR)
                out[t, j] = prior.level(rt[b.issuer][t]) + prior.b_term * np.log(T_ / 3.0)
            else:
                out[t, j] = last[j]
    return out
