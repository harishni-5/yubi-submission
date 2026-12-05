"""Out-of-sample benchmark harness.

Everything is evaluated on days >= fit_end (the engine never saw them while
choosing hyper-parameters). Metrics:

* next-trade accuracy: MAE / RMSE of predicted vs printed spread (bps)
* interval quality: empirical coverage, mean width, Winkler interval score
* Kupiec proportion-of-failures test on 90% / 99% intervals
* PIT histogram (uniformity => calibrated full distribution)
* staleness buckets: how accuracy & coverage degrade with time since last print
* latent truth (simulation only): error vs the *true* fair value of every bond
  on every day - including bonds that never trade, which is the actual problem
* manipulation resilience: how far a single off-market print moves the mark
* shadow-rating early warning: lead time vs agency downgrades, false alarms
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
from scipy.stats import chi2, norm

from ..analytics.shadow_rating import shadow_rating_series
from ..model.engine import EngineResult, MarkEngine
from .baselines import build_features, carry_marks, gbm_quantiles

STALE_BUCKETS = ((0, 5, "0-5d"), (6, 20, "6-20d"), (21, 60, "21-60d"), (61, 10 ** 9, ">60d"))


def kupiec(n: int, misses: int, alpha: float) -> dict:
    if n == 0:
        return {"lr": None, "p_value": None}
    x = misses
    p_hat = x / n
    def ll(p):
        p = min(max(p, 1e-12), 1 - 1e-12)
        return (n - x) * np.log(1 - p) + x * np.log(p)
    lr = -2 * (ll(alpha) - ll(p_hat))
    return {"lr": float(lr), "p_value": float(1 - chi2.cdf(lr, 1))}


def winkler(lo, hi, y, alpha):
    w = hi - lo
    pen = np.where(y < lo, 2 / alpha * (lo - y), 0) + np.where(y > hi, 2 / alpha * (y - hi), 0)
    return w + pen


def _bps(ls):
    return np.exp(ls)


def run_benchmark(res: EngineResult, include_gbm: bool = True, ablations: bool = True) -> dict:
    t0 = time.perf_counter()
    m = res.market
    fit_end = res.fit_end
    obs = MarkEngine.observed_log_spreads(m)
    feats = build_features(m, obs, res.prior)["rows"]
    truth_flag = np.array([t.injected_outlier for t in m.trades]) if m.truth is not None else None
    pos_of = res._trade_pos
    recs = {r.trade_id: r for r in res.records}

    test = []
    for row in feats:
        if row is None or row["day"] < fit_end:
            continue
        tr = m.trades[row["pos"]]
        rec = recs[tr.trade_id]
        clean_label = (not truth_flag[row["pos"]]) if truth_flag is not None else (not rec.flagged)
        test.append((row, rec, clean_label))
    gbm = gbm_quantiles(feats, fit_end) if include_gbm else {}

    y = np.array([r["y"] for r, _, c in test if c])
    k90 = res.level_idx(0.9)
    report = {"n_test_trades": int(len(y)), "fit_end_day": fit_end, "n_days": len(m.dates),
              "n_bonds": len(m.bonds), "n_trades_total": len(m.trades)}

    # --- TrueMark next-trade predictions
    tm_mu = np.array([rec.mu for r, rec, c in test if c])
    tm_S = np.array([rec.S for r, rec, c in test if c])
    days = np.array([rec.day for r, rec, c in test if c])
    prev = np.maximum(days - 1, 0)
    methods = {}

    def summarize(name, mu, lo=None, hi=None, alpha=0.1):
        err = _bps(mu) - _bps(y)
        d = {"mae_bps": float(np.mean(np.abs(err))), "rmse_bps": float(np.sqrt(np.mean(err ** 2))),
             "median_ae_bps": float(np.median(np.abs(err)))}
        if lo is not None:
            cov = (y >= lo) & (y <= hi)
            d.update({"coverage_90": float(np.mean(cov)),
                      "width_90_bps": float(np.mean(_bps(hi) - _bps(lo))),
                      "winkler_90_bps": float(np.mean(winkler(_bps(lo), _bps(hi), _bps(y), alpha))),
                      "kupiec_90": kupiec(len(y), int(np.sum(~cov)), alpha)})
        methods[name] = d

    sd = np.sqrt(tm_S)
    lo = tm_mu + res.q_lo[prev, k90] * sd
    hi = tm_mu + res.q_hi[prev, k90] * sd
    summarize("TrueMark (robust Kalman + ACI)", tm_mu, lo, hi)
    summarize("Kalman, Gaussian intervals (no conformal)", tm_mu, tm_mu - 1.645 * sd, tm_mu + 1.645 * sd)
    last = np.array([r["last"] for r, _, c in test if c])
    summarize("Last-trade carry (stale mark)", last)
    mx = np.array([r["matrix"] for r, _, c in test if c])
    summarize("Matrix pricing (SEBI-waterfall style)", mx)
    if gbm:
        g = np.array([gbm[r["pos"]] for r, _, c in test if c])
        summarize("Gradient-boosted quantile regression", g[:, 1], g[:, 0], g[:, 2])
    report["next_trade"] = methods

    # --- coverage at every level + Kupiec
    lv_rows = []
    for k, lv in enumerate(res.levels):
        lo_k = tm_mu + res.q_lo[prev, k] * sd
        hi_k = tm_mu + res.q_hi[prev, k] * sd
        miss = int(np.sum((y < lo_k) | (y > hi_k)))
        g_lo = tm_mu + norm.ppf((1 - lv) / 2) * sd
        g_hi = tm_mu - norm.ppf((1 - lv) / 2) * sd
        lv_rows.append({"level": lv, "conformal_coverage": 1 - miss / len(y),
                        "gaussian_coverage": float(np.mean((y >= g_lo) & (y <= g_hi))),
                        "kupiec": kupiec(len(y), miss, 1 - lv)})
    report["calibration"] = lv_rows

    # PIT histogram (conformal ECDF replay vs raw Gaussian)
    zs = (y - tm_mu) / sd
    report["pit"] = {"gaussian": np.histogram(norm.cdf(zs), bins=10, range=(0, 1))[0].tolist()}
    all_z = [rr.z for rr in res.records if rr.valid and not rr.flagged]
    all_d = [rr.day for rr in res.records if rr.valid and not rr.flagged]
    window = res.params.conformal_window
    pits = []
    for i, (z, d) in enumerate(zip(all_z, all_d)):
        hist = all_z[max(0, i - window):i]
        if d >= fit_end and len(hist) >= 40:
            pits.append((np.sum(np.array(hist) < z) + 0.5) / (len(hist) + 1))
    report["pit"]["conformal"] = np.histogram(pits, bins=10, range=(0, 1))[0].tolist()

    # --- staleness buckets
    stale = np.array([(r["stale"] if r["stale"] is not None else -1) for r, _, c in test if c])
    sb = []
    for a, b, lab in STALE_BUCKETS + ((-1, -1, "never traded before"),):
        mask = (stale >= a) & (stale <= b)
        if mask.sum() < 5:
            continue
        cov = (y[mask] >= lo[mask]) & (y[mask] <= hi[mask])
        sb.append({"bucket": lab, "n": int(mask.sum()),
                   "truemark_mae_bps": float(np.mean(np.abs(_bps(tm_mu[mask]) - _bps(y[mask])))),
                   "last_trade_mae_bps": float(np.mean(np.abs(_bps(last[mask]) - _bps(y[mask])))),
                   "matrix_mae_bps": float(np.mean(np.abs(_bps(mx[mask]) - _bps(y[mask])))),
                   "truemark_coverage_90": float(np.mean(cov)),
                   "truemark_width_90_bps": float(np.mean(_bps(hi[mask]) - _bps(lo[mask])))})
    report["staleness"] = sb

    # --- latent truth (simulation only)
    if m.truth is not None:
        T = m.truth.log_spread
        test_days = np.arange(len(m.dates)) >= fit_end
        active = np.array([[b.maturity > m.dates[t] for b in m.bonds] for t in range(len(m.dates))])
        mask = test_days[:, None] & active
        carry = carry_marks(m, obs, res.prior)
        lat = {"truemark_mae_bps": float(np.mean(np.abs(_bps(res.mu[mask]) - _bps(T[mask])))),
               "stale_mark_mae_bps": float(np.mean(np.abs(_bps(carry[mask]) - _bps(T[mask]))))}
        cov_rows = []
        for k, lv in enumerate(res.levels):
            sdl = np.sqrt(res.var)
            lo_l = res.mu + res.q_lo[:, k][:, None] * sdl
            hi_l = res.mu + res.q_hi[:, k][:, None] * sdl
            cov_rows.append({"level": lv, "coverage": float(np.mean(((T >= lo_l) & (T <= hi_l))[mask]))})
        lat["coverage"] = cov_rows
        # never-traded-so-far bonds
        nt = (res.last_trade_day < 0) & mask
        if nt.sum():
            lat["never_traded_truemark_mae_bps"] = float(np.mean(np.abs(_bps(res.mu[nt]) - _bps(T[nt]))))
            lat["never_traded_stale_mae_bps"] = float(np.mean(np.abs(_bps(carry[nt]) - _bps(T[nt]))))
            k90l = res.level_idx(0.9)
            sdl = np.sqrt(res.var)
            lo_l = res.mu + res.q_lo[:, k90l][:, None] * sdl
            hi_l = res.mu + res.q_hi[:, k90l][:, None] * sdl
            lat["never_traded_coverage_90"] = float(np.mean(((T >= lo_l) & (T <= hi_l))[nt]))
            lat["never_traded_bond_days"] = int(nt.sum())
        # price-space error
        report["latent_truth"] = lat

    # --- manipulation resilience
    if m.truth is not None:
        moves_tm, moves_lt = [], []
        led = {tid: (j, dx) for _, tid, j, dx in res.ledger}
        prev_obs = {}
        for tr, yy in zip(m.trades, obs):
            if yy is None:
                continue
            j = res.bond_index[tr.isin]
            if tr.injected_outlier and tr.day >= fit_end and tr.trade_id in led:
                jj, dx = led[tr.trade_id]
                rec = recs[tr.trade_id]
                base = np.exp(rec.mu)
                Tn = max((m.bonds[j].maturity - m.dates[tr.day]).days / 365.0, 0.05)
                coef = np.array([1, 1, 1, 1, np.log(Tn / 3.0)])
                K, N, M = res.space_shape
                bi = res.issuer_index[m.bonds[j].issuer]
                idx = [0, 1 + res.sector_index[m.bonds[j].sector], 1 + K + bi, 1 + K + N + j, 1 + K + N + M]
                dmu = float(coef @ dx[idx])
                moves_tm.append(abs(base * (np.exp(dmu) - 1)))
                if j in prev_obs:
                    moves_lt.append(abs(np.exp(yy) - np.exp(prev_obs[j])))
            prev_obs[j] = yy
        if moves_tm:
            report["manipulation"] = {
                "n_injected_prints": len(moves_tm),
                "truemark_median_move_bps": float(np.median(moves_tm)),
                "truemark_p95_move_bps": float(np.percentile(moves_tm, 95)),
                "last_trade_median_move_bps": float(np.median(moves_lt)) if moves_lt else None,
                "last_trade_p95_move_bps": float(np.percentile(moves_lt, 95)) if moves_lt else None,
            }
        fl = np.array([recs[t.trade_id].flagged for t in m.trades if recs[t.trade_id].valid])
        lab = np.array([t.injected_outlier for t in m.trades if recs[t.trade_id].valid])
        report.setdefault("manipulation", {}).update({
            "flag_recall": float((fl & lab).sum() / max(lab.sum(), 1)),
            "flag_precision": float((fl & lab).sum() / max(fl.sum(), 1)),
        })

    # --- shadow rating early warning
    if m.truth is not None:
        report["early_warning"] = early_warning_backtest(res)

    # --- ablation: no robust gating
    if ablations and m.truth is not None:
        p_nr = replace(res.params, gate_k=1e9, flag_k=1e9, cusum_h=1e9)
        r_nr = MarkEngine(p_nr).run(m, calibrate=False)
        T = m.truth.log_spread
        test_days = np.arange(len(m.dates)) >= fit_end
        active = np.array([[b.maturity > m.dates[t] for b in m.bonds] for t in range(len(m.dates))])
        mask = test_days[:, None] & active
        report["ablation_no_robust"] = {
            "latent_mae_bps": float(np.mean(np.abs(_bps(r_nr.mu[mask]) - _bps(T[mask])))),
            "latent_mae_bps_robust": report["latent_truth"]["truemark_mae_bps"],
        }
    report["timings"] = dict(res.timings)
    report["timings"]["benchmark_s"] = time.perf_counter() - t0
    report["params"] = {"theta_q": res.params.theta_q, "theta_r": res.params.theta_r,
                        "prior": res.prior.__dict__}
    return report


def early_warning_backtest(res: EngineResult, notches: int = 2, prob: float = 0.8) -> dict:
    m = res.market
    rows = []
    false_alarm_issuers = []
    distressed = set(m.truth.distressed_issuers)
    for iss in m.issuers:
        ser = shadow_rating_series(res, iss)
        alert_days = [t for t, pr in enumerate(ser["prob_worse"]) if pr >= prob and ser["gap"][t] >= notches]
        i = res.issuer_index[iss]
        agency = res.rating_hist[:, i]
        if iss in distressed:
            base = agency[0]
            # first agency cut of >= 2 notches relative to start
            cut = next((t for t in range(len(agency)) if agency[t] >= base + 2), None)
            first_alert = alert_days[0] if alert_days else None
            rows.append({"issuer": iss, "first_alert_day": first_alert, "agency_cut_day": cut,
                         "lead_days": (cut - first_alert) if (cut is not None and first_alert is not None) else None})
        else:
            if alert_days:
                false_alarm_issuers.append(iss)
    leads = [r["lead_days"] for r in rows if r["lead_days"] is not None]
    return {"distressed": rows,
            "median_lead_business_days": float(np.median(leads)) if leads else None,
            "detected": sum(r["first_alert_day"] is not None for r in rows),
            "n_distressed": len(rows),
            "false_alarm_issuers": false_alarm_issuers,
            "n_healthy_issuers": len(m.issuers) - len(rows)}
