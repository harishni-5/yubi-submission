"""Market-implied ("shadow") ratings and rating-lag early warning.

Motivation: IL&FS was rated AAA until weeks before default and was then cut
by ~8 notches in days; fund NAVs fell up to 25% overnight. Spreads moved
first. We invert the (estimated, not hard-coded) rating->spread relation

    log s_issuer = a + b_notch * notch

to get a posterior over the issuer's market-implied notch:

    implied ~ N((mu_issuer - a)/b_notch, var_issuer / b_notch^2)

and report P(implied >= agency + n) - a probabilistic downgrade warning.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..data.schema import RATING_SCALE


def shadow_rating_series(res, issuer: str, notches: int = 2) -> dict:
    i = res.issuer_index[issuer]
    a, b = res.prior.a, res.prior.b_notch
    implied = (res.iss_mu[:, i] - a) / b
    sd = np.sqrt(res.iss_var[:, i]) / b
    agency = res.rating_hist[:, i].astype(float)
    gap = implied - agency
    prob = 1 - norm.cdf((agency + notches - 0.5 - implied) / np.maximum(sd, 1e-9))
    out = {"issuer": issuer, "implied": implied.tolist(), "implied_sd": sd.tolist(),
           "agency": agency.tolist(), "gap": gap.tolist(), "prob_worse": prob.tolist(),
           "dates": [d.isoformat() for d in res.market.dates]}
    if res.market.truth is not None:
        out["true_implied"] = ((res.market.truth.issuer_log_spread[:, i] - a) / b).tolist()
    return out


def shadow_table(res, day: int, notches: int = 2) -> list:
    a, b = res.prior.a, res.prior.b_notch
    rows = []
    for iss, i in res.issuer_index.items():
        implied = (res.iss_mu[day, i] - a) / b
        sd = np.sqrt(res.iss_var[day, i]) / b
        agency = int(res.rating_hist[day, i])
        p_worse = 1 - norm.cdf((agency + notches - 0.5 - implied) / max(sd, 1e-9))
        p_better = norm.cdf((agency - notches + 0.5 - implied) / max(sd, 1e-9))
        # 20-business-day momentum of issuer spread
        d0 = max(0, day - 20)
        mom = float(np.exp(res.iss_mu[day, i]) - np.exp(res.iss_mu[d0, i]))
        status = "WATCH-DOWN" if p_worse >= 0.8 else ("WATCH-UP" if p_better >= 0.8 else "ALIGNED")
        sector = next(bb.sector for bb in res.market.bonds if bb.issuer == iss)
        rows.append({
            "issuer": iss, "sector": sector,
            "agency_rating": RATING_SCALE[agency],
            "implied_rating": RATING_SCALE[int(np.clip(round(implied), 0, len(RATING_SCALE) - 2))],
            "implied_notch": float(implied), "implied_sd": float(sd),
            "gap_notches": float(implied - agency),
            "prob_downgrade_gap": float(p_worse), "prob_upgrade_gap": float(p_better),
            "issuer_spread_bps": float(np.exp(res.iss_mu[day, i])),
            "spread_change_20d_bps": mom, "status": status,
        })
    rows.sort(key=lambda r: -r["gap_notches"])
    return rows
