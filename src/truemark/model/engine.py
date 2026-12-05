"""TrueMark valuation engine: robust dynamic factor filter + online conformal.

Pipeline (strictly causal - the mark on day t only uses information <= t):

  trades --(bond math)--> observed log-spreads
         --(robust Kalman)--> posterior over market/sector/issuer/bond states
         --(adaptive conformal)--> calibrated predictive intervals
         --(monotone price map)--> clean-price point estimate + intervals

Hyper-parameters (noise scales) are chosen by maximising the robust one-step
predictive likelihood on the first ``fit_fraction`` of history only. The
remaining history is a pure out-of-sample test set for benchmarks.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
from scipy.stats import norm

from ..bondmath import (Bond, dirty_price_from_spread, price_spread_interval, risk_measures,
                        spread_from_dirty_price, yield_from_dirty_price)
from ..data.schema import MarketData, rating_notch
from .conformal import DEFAULT_LEVELS, AdaptiveConformal
from .statespace import CreditStateSpace

LOG_TENOR_FLOOR = 0.05


@dataclass(frozen=True)
class EngineParams:
    # process noise per business day (log-spread variance)
    q_market: float = 0.004 ** 2
    q_sector: float = 0.004 ** 2
    q_issuer: float = 0.006 ** 2
    q_bond: float = 0.0005 ** 2
    q_term: float = 0.0001 ** 2
    # prior variances
    p_market: float = 0.15 ** 2
    p_sector: float = 0.15 ** 2
    p_issuer: float = 0.35 ** 2
    p_bond: float = 0.12 ** 2
    p_term: float = 0.05 ** 2
    # observation noise R(size) = theta_r * (r0^2 + r1^2/size)
    r0: float = 0.02
    r1: float = 0.05
    theta_q: float = 1.0
    theta_r: float = 1.0
    ref_size_cr: float = 5.0
    rating_obs_sd: float = 0.30
    # robustness
    gate_k: float = 3.0
    flag_k: float = 4.0
    cusum_drift: float = 0.5
    cusum_h: float = 5.0
    cusum_clip: float = 4.0
    break_var: float = 0.25 ** 2
    # calibration
    levels: tuple = DEFAULT_LEVELS
    aci_gamma: float = 0.01
    conformal_window: int = 800
    # estimation
    fit_fraction: float = 0.4
    snapshot_every: int = 5
    abstain_sd: float = 0.45   # posterior sd of log-spread above which we abstain


@dataclass
class TradeRecord:
    trade_id: int
    day: int
    j: int
    log_spread: float
    size_cr: float
    mu: float = np.nan
    S: float = np.nan
    z: float = np.nan
    weight: float = 1.0
    flagged: bool = False
    regime_break: bool = False
    valid: bool = True


@dataclass
class Prior:
    a: float
    b_notch: float
    b_term: float
    n_used: int
    source: str

    def level(self, notch: float) -> float:
        return self.a + self.b_notch * notch


@dataclass
class EngineResult:
    market: MarketData
    params: EngineParams
    prior: Prior
    mu: np.ndarray            # (T, M) posterior mean log-spread (bps)
    var: np.ndarray           # (T, M) posterior variance (latent)
    iss_mu: np.ndarray        # (T, N) issuer level @3y
    iss_var: np.ndarray
    q_lo: np.ndarray          # (T, L) standardised conformal multipliers
    q_hi: np.ndarray
    alpha_t: np.ndarray       # (T, L)
    x_hist: np.ndarray        # (T, n) state means
    P_snap: dict              # day -> covariance snapshot (float32)
    records: list             # TradeRecord list (all trades)
    ledger: list              # (day, trade_id, j, dx float32)
    breaks: list              # (day, issuer, direction)
    rating_hist: np.ndarray   # (T, N) agency notch in force
    last_trade_day: np.ndarray  # (T, M) last trade day index (-1 none)
    fit_end: int
    timings: dict
    conformal: AdaptiveConformal
    space_shape: tuple
    bond_index: dict = field(default_factory=dict)
    issuer_index: dict = field(default_factory=dict)
    sector_index: dict = field(default_factory=dict)

    # --------------------------------------------------------------
    @property
    def levels(self) -> tuple:
        return self.params.levels

    def R(self, size_cr: float) -> float:
        p = self.params
        return p.theta_r * (p.r0 ** 2 + p.r1 ** 2 / max(size_cr, 1e-3))

    def bond(self, isin: str) -> Bond:
        return self.market.bonds[self.bond_index[isin]]

    def active(self, j: int, day: int) -> bool:
        return self.market.bonds[j].maturity > self.market.dates[day]

    def level_idx(self, level: float) -> int:
        return int(np.argmin(np.abs(np.array(self.levels) - level)))

    def log_spread_interval(self, j: int, day: int, level: float, kind: str = "fair",
                            size_cr: Optional[float] = None) -> tuple:
        k = self.level_idx(level)
        v = self.var[day, j]
        if kind == "trade":
            v = v + self.R(size_cr or self.params.ref_size_cr)
        sd = np.sqrt(v)
        return self.mu[day, j] + self.q_lo[day, k] * sd, self.mu[day, j] + self.q_hi[day, k] * sd

    def confidence_grade(self, width_pts: float, prior_only: bool) -> str:
        if prior_only:
            return "E"
        for g, lim in (("A", 0.6), ("B", 1.2), ("C", 2.5), ("D", 5.0)):
            if width_pts < lim:
                return g
        return "E"

    def valuation(self, isin: str, day: int, levels=(0.5, 0.9, 0.99), with_risk: bool = True) -> dict:
        j = self.bond_index[isin]
        b = self.market.bonds[j]
        d = self.market.dates[day]
        if not self.active(j, day):
            return {"isin": isin, "status": "MATURED", "date": d.isoformat()}
        curve = self.market.curves[day]
        mu, v = float(self.mu[day, j]), float(self.var[day, j])
        s_med = np.exp(mu) / 1e4
        dirty = dirty_price_from_spread(b, d, s_med, curve)
        acc = b.accrued(d)
        clean = dirty - acc
        ytm = yield_from_dirty_price(b, d, dirty)
        bands = {}
        for lv in levels:
            lo, hi = self.log_spread_interval(j, day, lv, "fair")
            p_lo, p_hi = price_spread_interval(b, d, np.exp(lo) / 1e4, np.exp(hi) / 1e4, curve)
            tlo, thi = self.log_spread_interval(j, day, lv, "trade")
            tp_lo, tp_hi = price_spread_interval(b, d, np.exp(tlo) / 1e4, np.exp(thi) / 1e4, curve)
            bands[f"{int(round(lv * 100))}"] = {
                "price_lo": p_lo, "price_hi": p_hi,
                "spread_lo_bps": float(np.exp(lo)), "spread_hi_bps": float(np.exp(hi)),
                "trade_price_lo": tp_lo, "trade_price_hi": tp_hi,
            }
        w90 = bands.get("90", next(iter(bands.values())))
        width = w90["price_hi"] - w90["price_lo"]
        ltd = int(self.last_trade_day[day, j])
        iss_i = self.issuer_index[b.issuer]
        iss_last = int(self.last_trade_day[day, [jj for jj, bb in enumerate(self.market.bonds) if bb.issuer == b.issuer]].max())
        prior_only = iss_last < 0
        sd = float(np.sqrt(v))
        out = {
            "isin": isin, "issuer": b.issuer, "sector": b.sector, "date": d.isoformat(), "day": day,
            "status": "OK",
            "clean_price": clean, "dirty_price": dirty, "accrued": acc, "ytm": ytm,
            "spread_bps": float(np.exp(mu)), "log_spread_sd": sd,
            "bands": bands,
            "width_90_pts": width,
            "grade": self.confidence_grade(width, prior_only),
            "abstain": bool(sd > self.params.abstain_sd),
            "prior_only": prior_only,
            "days_since_trade": (day - ltd) if ltd >= 0 else None,
            "days_since_issuer_trade": (day - iss_last) if iss_last >= 0 else None,
            "agency_rating": _rating_name(self.rating_hist[day, iss_i]),
            "coupon": b.coupon, "maturity": b.maturity.isoformat(), "frequency": b.frequency,
            "daycount": b.daycount, "issue_size_cr": b.issue_size_cr,
            "callable": bool(b.call_schedule),
        }
        if with_risk:
            out["risk"] = risk_measures(b, d, s_med, curve).to_dict()
        return out

    def history(self, isin: str, levels=(0.5, 0.9, 0.99), stride: int = 1) -> dict:
        j = self.bond_index[isin]
        b = self.market.bonds[j]
        days = [t for t in range(0, len(self.market.dates), stride) if self.active(j, t)]
        out = {"dates": [], "median": []}
        for lv in levels:
            out[f"lo{int(lv * 100)}"] = []
            out[f"hi{int(lv * 100)}"] = []
        truth = [] if self.market.truth is not None else None
        stale = []
        for t in days:
            d = self.market.dates[t]
            c = self.market.curves[t]
            acc = b.accrued(d)
            out["dates"].append(d.isoformat())
            out["median"].append(dirty_price_from_spread(b, d, np.exp(self.mu[t, j]) / 1e4, c) - acc)
            for lv in levels:
                lo, hi = self.log_spread_interval(j, t, lv, "fair")
                p_lo, p_hi = price_spread_interval(b, d, np.exp(lo) / 1e4, np.exp(hi) / 1e4, c)
                out[f"lo{int(lv * 100)}"].append(p_lo)
                out[f"hi{int(lv * 100)}"].append(p_hi)
            if truth is not None:
                truth.append(dirty_price_from_spread(b, d, np.exp(self.market.truth.log_spread[t, j]) / 1e4, c) - acc)
            ltd = int(self.last_trade_day[t, j])
            stale.append(None if ltd < 0 else t - ltd)
        out["truth"] = truth
        out["days_since_trade"] = stale
        trades = []
        for r in self.records:
            if r.j == j and r.valid:
                tr = self.market.trades[self._trade_pos[r.trade_id]]
                trades.append({"date": self.market.dates[r.day].isoformat(), "price": tr.clean_price,
                               "size_cr": tr.size_cr, "z": r.z, "flagged": r.flagged,
                               "weight": r.weight, "break": r.regime_break})
        out["trades"] = trades
        return out

    @property
    def _trade_pos(self) -> dict:
        if not hasattr(self, "_tp"):
            self._tp = {t.trade_id: k for k, t in enumerate(self.market.trades)}
        return self._tp

    def nearest_P(self, day: int) -> np.ndarray:
        keys = [k for k in self.P_snap if k <= day]
        k = max(keys) if keys else min(self.P_snap)
        return self.P_snap[k].astype(float)


def _rating_name(n) -> str:
    from ..data.schema import RATING_SCALE
    return RATING_SCALE[int(n)] if n >= 0 else "NR"


# ======================================================================
class MarkEngine:
    def __init__(self, params: EngineParams | None = None):
        self.params = params or EngineParams()

    # ------------------------------------------------------------------
    @staticmethod
    def observed_log_spreads(market: MarketData) -> list:
        """Convert every print to an observed log-spread via exact bond math."""
        out = []
        for t in market.trades:
            b = market.bonds[_index(market)[t.isin]]
            d = market.dates[t.day]
            if b.maturity <= d:
                out.append(None)
                continue
            try:
                dirty = t.clean_price + b.accrued(d)
                s = spread_from_dirty_price(b, d, dirty, market.curves[t.day])
                out.append(float(np.log(s * 1e4)) if s > 1e-6 else None)
            except ValueError:
                out.append(None)
        return out

    @staticmethod
    def fit_prior(market: MarketData, obs: list, fit_end: int) -> Prior:
        """Robust (Huber-IRLS) regression log s = a + b_n*notch + b_t*log(T/3)."""
        rating_now = {r.issuer: rating_notch(r.rating) for r in market.ratings if r.day == 0}
        actions = [r for r in market.ratings if r.day > 0]
        X, y = [], []
        cur = dict(rating_now)
        ai = 0
        idx = _index(market)
        for t, ls in zip(market.trades, obs):
            while ai < len(actions) and actions[ai].day <= t.day:
                cur[actions[ai].issuer] = rating_notch(actions[ai].rating)
                ai += 1
            if t.day >= fit_end or ls is None:
                continue
            b = market.bonds[idx[t.isin]]
            if b.issuer not in cur:
                continue
            T = max((b.maturity - market.dates[t.day]).days / 365.0, LOG_TENOR_FLOOR)
            X.append([1.0, cur[b.issuer], np.log(T / 3.0)])
            y.append(ls)
        if len(y) < 15 or len({row[1] for row in X}) < 3:
            return Prior(np.log(80.0), 0.25, 0.10, len(y), "weak-default")
        X, y = np.array(X), np.array(y)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        for _ in range(30):
            r = y - X @ beta
            s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
            w = np.minimum(1.0, 1.345 * s / np.maximum(np.abs(r), 1e-12))
            Wx = X * w[:, None]
            beta_new = np.linalg.solve(X.T @ Wx + 1e-8 * np.eye(3), Wx.T @ y)
            if np.max(np.abs(beta_new - beta)) < 1e-10:
                beta = beta_new
                break
            beta = beta_new
        return Prior(float(beta[0]), float(max(beta[1], 0.05)), float(beta[2]), len(y), "huber-regression")

    # ------------------------------------------------------------------
    def calibrate(self, market: MarketData, obs: list | None = None,
                  grid_q=(0.25, 0.5, 1.0, 2.0, 4.0), grid_r=(0.5, 1.0, 2.0)) -> EngineParams:
        """Grid-search MLE of noise scales on the fit window only."""
        obs = obs if obs is not None else self.observed_log_spreads(market)
        fit_end = max(1, int(self.params.fit_fraction * len(market.dates)))
        best, best_ll = self.params, -np.inf
        for tq in grid_q:
            for tr in grid_r:
                p = replace(self.params, theta_q=tq, theta_r=tr)
                ll = MarkEngine(p)._run(market, obs, max_day=fit_end, record=False)
                if ll > best_ll:
                    best, best_ll = p, ll
        return best

    def run(self, market: MarketData, calibrate: bool = True) -> EngineResult:
        t0 = time.perf_counter()
        obs = self.observed_log_spreads(market)
        t1 = time.perf_counter()
        if calibrate:
            self.params = self.calibrate(market, obs)
        t2 = time.perf_counter()
        res = self._run(market, obs, max_day=len(market.dates), record=True)
        t3 = time.perf_counter()
        res.timings = {"bond_math_s": t1 - t0, "calibration_s": t2 - t1, "filter_s": t3 - t2,
                       "n_trades": len(market.trades),
                       "us_per_trade_update": 1e6 * (t3 - t2) / max(1, len(market.trades))}
        return res

    # ------------------------------------------------------------------
    def _run(self, market: MarketData, obs: list, max_day: int, record: bool):
        p = self.params
        T, M = len(market.dates), len(market.bonds)
        sectors = market.sectors
        issuers = market.issuers
        K, N = len(sectors), len(issuers)
        s_idx = {s: k for k, s in enumerate(sectors)}
        i_idx = {s: i for i, s in enumerate(issuers)}
        b_idx = _index(market)
        bond_k = np.array([s_idx[b.sector] for b in market.bonds])
        bond_i = np.array([i_idx[b.issuer] for b in market.bonds])
        fit_end = max(1, int(p.fit_fraction * T))
        prior = self.fit_prior(market, obs, fit_end)

        ss = CreditStateSpace(K, N, M)
        n = ss.n
        rating0 = {r.issuer: rating_notch(r.rating) for r in market.ratings if r.day == 0}
        # prior means
        ss.x[0] = prior.a
        for i, iss in enumerate(issuers):
            ss.x[ss.i_iss(i)] = prior.b_notch * rating0.get(iss, 7)
        ss.x[ss.i_term()] = prior.b_term
        diag = np.empty(n)
        diag[0] = p.p_market
        diag[1:1 + K] = p.p_sector
        diag[1 + K:1 + K + N] = np.array([p.p_issuer if iss in rating0 else 4 * p.p_issuer for iss in issuers])
        diag[1 + K + N:1 + K + N + M] = p.p_bond
        diag[-1] = p.p_term
        ss.P = np.diag(diag)
        q = np.empty(n)
        q[0] = p.q_market
        q[1:1 + K] = p.q_sector
        q[1 + K:1 + K + N] = p.q_issuer
        q[1 + K + N:1 + K + N + M] = p.q_bond
        q[-1] = p.q_term
        ss.q = q * p.theta_q

        def R(size):
            return p.theta_r * (p.r0 ** 2 + p.r1 ** 2 / max(size, 1e-3))

        conf = AdaptiveConformal(p.levels, p.aci_gamma, p.conformal_window)
        L = len(p.levels)
        # day -> trades
        by_day = [[] for _ in range(T)]
        for pos, t in enumerate(market.trades):
            by_day[t.day].append(pos)
        ratings_by_day = [[] for _ in range(T)]
        for r in market.ratings:
            if r.day > 0:
                ratings_by_day[r.day].append(r)

        if record:
            mu_h = np.full((T, M), np.nan)
            var_h = np.full((T, M), np.nan)
            imu_h = np.zeros((T, N))
            ivar_h = np.zeros((T, N))
            qlo_h = np.zeros((T, L))
            qhi_h = np.zeros((T, L))
            at_h = np.zeros((T, L))
            x_h = np.zeros((T, n), dtype=np.float32)
            P_snap = {}
            rating_hist = np.zeros((T, N), dtype=int)
            ltd_h = np.full((T, M), -1, dtype=np.int32)
            records, ledger, breaks = [], [], []
        cur_rating = np.array([rating0.get(iss, -1) for iss in issuers])
        last_trade = np.full(M, -1, dtype=np.int32)
        cus_p = np.zeros(N)
        cus_n = np.zeros(N)
        loglik = 0.0

        IDX = np.zeros((M, 5), dtype=int)
        COEF = np.ones((M, 5))
        for j in range(M):
            IDX[j] = [0, 1 + bond_k[j], 1 + K + bond_i[j], 1 + K + N + j, n - 1]
        I_IDX = np.array([[0, 1 + s_idx[market.bonds[[bb.issuer for bb in market.bonds].index(iss)].sector], 1 + K + i]
                          for i, iss in enumerate(issuers)])
        iss_sector = I_IDX[:, 1] - 1

        for t in range(max_day):
            d = market.dates[t]
            if t > 0:
                gap = (d - market.dates[t - 1]).days
                ss.predict(gap * 5.0 / 7.0)
            # agency rating actions are (lagging) soft evidence on issuer level
            for r in ratings_by_day[t]:
                i = i_idx[r.issuer]
                nn = rating_notch(r.rating)
                cur_rating[i] = nn
                if nn >= 14:  # 'D' - default: evidence of very wide spreads
                    nn = 13
                idx, coef = ss.issuer_h(iss_sector[i], i)
                ss.update(idx, coef, prior.level(nn), p.rating_obs_sd ** 2, gate_k=None)
            tenor_rel = np.array([np.log(max((b.maturity - d).days / 365.0, LOG_TENOR_FLOOR) / 3.0)
                                  for b in market.bonds])
            for pos in by_day[t]:
                tr = market.trades[pos]
                j = b_idx[tr.isin]
                y = obs[pos]
                rec = TradeRecord(tr.trade_id, t, j, np.nan if y is None else y, tr.size_cr)
                if y is None:
                    rec.valid = False
                    if record:
                        records.append(rec)
                    continue
                i = bond_i[j]
                idx, coef = IDX[j], np.array([1.0, 1.0, 1.0, 1.0, tenor_rel[j]])
                mu, var = ss.predictive(idx, coef)
                Rj = R(tr.size_cr)
                S = var + Rj
                z = (y - mu) / np.sqrt(S)
                # --- regime-break detection (two-sided CUSUM per issuer)
                zc = float(np.clip(z, -p.cusum_clip, p.cusum_clip))
                cus_p[i] = max(0.0, cus_p[i] + zc - p.cusum_drift)
                cus_n[i] = max(0.0, cus_n[i] - zc - p.cusum_drift)
                brk = False
                if cus_p[i] > p.cusum_h or cus_n[i] > p.cusum_h:
                    direction = 1 if cus_p[i] > p.cusum_h else -1
                    ss.inflate(ss.i_iss(i), p.break_var)
                    cus_p[i] = cus_n[i] = 0.0
                    brk = True
                    if record:
                        breaks.append((t, issuers[i], direction))
                flagged = (abs(z) > p.flag_k) and not brk
                if not flagged:
                    conf.observe(z)
                    loglik += -0.5 * (min(z * z, 16.0) + np.log(2 * np.pi * S))
                else:
                    loglik += -0.5 * (16.0 + np.log(2 * np.pi * S))
                upd = ss.update(idx, coef, y, Rj, gate_k=None if brk else p.gate_k)
                last_trade[j] = t
                if record:
                    rec.mu, rec.S, rec.z, rec.weight = mu, S, z, upd.weight
                    rec.flagged, rec.regime_break = flagged, brk
                    records.append(rec)
                    ledger.append((t, tr.trade_id, j, upd.dx.astype(np.float32)))
            if record:
                COEF[:, 4] = tenor_rel
                m_all, v_all = ss.batch_predictive(IDX, COEF)
                mu_h[t] = m_all
                var_h[t] = v_all
                im, iv = ss.batch_predictive(I_IDX, np.ones((N, 3)))
                imu_h[t], ivar_h[t] = im, iv
                snap = conf.snapshot()
                qlo_h[t], qhi_h[t], at_h[t] = snap.q_lo, snap.q_hi, snap.alpha_t
                x_h[t] = ss.x
                rating_hist[t] = cur_rating
                ltd_h[t] = last_trade
                if t % p.snapshot_every == 0 or t == max_day - 1:
                    P_snap[t] = ss.P.astype(np.float32)

        if not record:
            return loglik
        res = EngineResult(
            market=market, params=p, prior=prior, mu=mu_h, var=var_h, iss_mu=imu_h, iss_var=ivar_h,
            q_lo=qlo_h, q_hi=qhi_h, alpha_t=at_h, x_hist=x_h, P_snap=P_snap, records=records,
            ledger=ledger, breaks=breaks, rating_hist=rating_hist, last_trade_day=ltd_h,
            fit_end=fit_end, timings={}, conformal=conf, space_shape=(K, N, M),
            bond_index=b_idx, issuer_index=i_idx, sector_index=s_idx,
        )
        res.final_x = ss.x.copy()
        res.final_P = ss.P.copy()
        return res


def _index(market: MarketData) -> dict:
    cache = getattr(market, "_bidx", None)
    if cache is None:
        cache = {b.isin: j for j, b in enumerate(market.bonds)}
        market._bidx = cache
    return cache
