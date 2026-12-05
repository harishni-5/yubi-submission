"""Application service: owns the market, the fitted engine and caches.

The API layer and the AI assistant both call this facade, so every number a
user sees - in a chart, a table, or a chatbot answer - comes from one place.
"""
from __future__ import annotations

import threading
import time
from dataclasses import replace
from datetime import date

import numpy as np

from .ai.llm import LLMClient
from .analytics.attribution import evidence_waterfall
from .analytics.investor import dispute_arbiter, exit_planner, quote_check, trade_rate
from .analytics.portfolio import portfolio_valuation, volatility_laundering
from .analytics.scenarios import news_what_if, price_new_bond, stress_test
from .analytics.shadow_rating import shadow_rating_series, shadow_table
from .data.schema import MarketData
from .data.simulator import SimConfig, simulate_market
from .evaluation.baselines import carry_marks
from .evaluation.benchmark import run_benchmark
from .model.engine import EngineParams, MarkEngine


class TrueMarkService:
    def __init__(self, market: MarketData | None = None, params: EngineParams | None = None,
                 llm: LLMClient | None = None, run_benchmarks: bool = True):
        self.lock = threading.RLock()
        self.llm = llm or LLMClient()
        self.params = params or EngineParams()
        self.load(market or simulate_market(SimConfig()), run_benchmarks=run_benchmarks)

    # ------------------------------------------------------------------
    def load(self, market: MarketData, run_benchmarks: bool = True) -> None:
        with self.lock:
            t0 = time.perf_counter()
            self.market = market
            self.res = MarkEngine(replace(self.params)).run(market)
            self.obs = MarkEngine.observed_log_spreads(market)
            self.carry = carry_marks(market, self.obs, self.res.prior)
            self.benchmark = run_benchmark(self.res) if run_benchmarks else None
            self.load_seconds = time.perf_counter() - t0
            self._hist_cache = {}

    def regenerate(self, **cfg) -> dict:
        allowed = {k: v for k, v in cfg.items() if k in SimConfig.__dataclass_fields__ and v is not None}
        allowed["n_issuers"] = int(min(max(allowed.get("n_issuers", 48), 5), 200))
        allowed["n_days"] = int(min(max(allowed.get("n_days", 500), 120), 1000))
        self.load(simulate_market(SimConfig(**allowed)))
        return self.summary()

    @property
    def last_day(self) -> int:
        return len(self.market.dates) - 1

    def day_of(self, d: str | None) -> int:
        if not d:
            return self.last_day
        try:
            return self.market.day_index(date.fromisoformat(d))
        except ValueError:
            return self.last_day

    def resolve_isin(self, key: str | None) -> str | None:
        if not key:
            return None
        if key in self.res.bond_index:
            return key
        k = key.strip().lower()
        for b in self.market.bonds:
            if b.issuer.lower() == k or b.isin.lower() == k:
                return b.isin
        for b in self.market.bonds:
            if k in b.issuer.lower():
                return b.isin
        return None

    # ------------------------------------------------------------------
    def summary(self) -> dict:
        m = self.market
        day = self.last_day
        return {"name": m.name, "seed": m.seed, "n_bonds": len(m.bonds), "n_issuers": len(m.issuers),
                "n_trades": len(m.trades), "start": m.dates[0].isoformat(), "end": m.dates[-1].isoformat(),
                "n_days": len(m.dates), "fit_end_date": m.dates[self.res.fit_end].isoformat(),
                "sectors": m.sectors, "load_seconds": self.load_seconds, "simulated": m.truth is not None,
                "stress_date": m.dates[m.truth.stress_day].isoformat() if m.truth and m.truth.stress_day else None,
                "llm": self.llm.status(), "params": {"theta_q": self.res.params.theta_q,
                                                     "theta_r": self.res.params.theta_r},
                "prior": self.res.prior.__dict__, "dates": [d.isoformat() for d in m.dates],
                "last_day": day}

    def universe(self, day: int) -> list:
        rows = []
        for b in self.market.bonds:
            if b.maturity <= self.market.dates[day]:
                continue
            v = self.res.valuation(b.isin, day, levels=(0.9,), with_risk=False)
            rows.append({k: v[k] for k in ("isin", "issuer", "sector", "clean_price", "ytm", "spread_bps",
                                           "width_90_pts", "grade", "abstain", "days_since_trade",
                                           "agency_rating", "coupon", "maturity", "issue_size_cr", "callable")}
                        | {"lo90": v["bands"]["90"]["price_lo"], "hi90": v["bands"]["90"]["price_hi"]})
        sh = {r["issuer"]: r for r in shadow_table(self.res, day)}
        flagged_today = {self.res.market.bonds[r.j].isin for r in self.res.records
                         if r.day == day and r.flagged}
        for r in rows:
            s = sh[r["issuer"]]
            r["implied_rating"] = s["implied_rating"]
            r["shadow_status"] = s["status"]
            r["outlier_print_today"] = r["isin"] in flagged_today
        return rows

    def kpis(self, day: int) -> dict:
        u = self.universe(day)
        ds = [r["days_since_trade"] for r in u]
        traded = sum(1 for x in ds if x == 0)
        stale30 = sum(1 for x in ds if x is None or x > 30)
        watch = sum(1 for r in shadow_table(self.res, day) if r["status"] == "WATCH-DOWN")
        grades = {}
        for r in u:
            grades[r["grade"]] = grades.get(r["grade"], 0) + 1
        return {"date": self.market.dates[day].isoformat(), "n_active": len(u), "traded_today": traded,
                "stale_over_30d": stale30, "never_traded": sum(1 for x in ds if x is None),
                "watch_down": watch, "grades": grades,
                "median_width_90_pts": float(np.median([r["width_90_pts"] for r in u])) if u else None,
                "flags_today": sum(1 for r in u if r["outlier_print_today"])}

    def bond_detail(self, isin: str, day: int) -> dict:
        v = self.res.valuation(isin, day)
        j = self.res.bond_index[isin]
        v["liquidity"] = trade_rate(self.res, j, day)
        v["attribution"] = evidence_waterfall(self.res, isin, day)
        iss = self.market.bonds[j].issuer
        sh = next(r for r in shadow_table(self.res, day) if r["issuer"] == iss)
        v["shadow"] = sh
        if self.market.truth is not None:
            from .bondmath import dirty_price_from_spread
            b = self.market.bonds[j]
            d = self.market.dates[day]
            v["truth_clean"] = dirty_price_from_spread(b, d, np.exp(self.market.truth.log_spread[day, j]) / 1e4,
                                                       self.market.curves[day]) - b.accrued(d)
        from .bondmath import cashflow_table
        b = self.market.bonds[j]
        v["cashflows"] = cashflow_table(b, self.market.dates[day], v["spread_bps"] / 1e4, self.market.curves[day])
        return v

    def history(self, isin: str) -> dict:
        if isin not in self._hist_cache:
            n = len(self.market.dates)
            self._hist_cache[isin] = self.res.history(isin, stride=1 if n <= 600 else 2)
        return self._hist_cache[isin]

    # thin wrappers -----------------------------------------------------
    def quote(self, **kw):
        return quote_check(self.res, **kw)

    def dispute(self, **kw):
        return dispute_arbiter(self.res, **kw)

    def exit_plan(self, **kw):
        return exit_planner(self.res, **kw)

    def stress(self, **kw):
        return stress_test(self.res, **kw)

    def new_bond(self, day, bond, issuer=None, sector=None, rating=None):
        return price_new_bond(self.res, day, bond, issuer, sector, rating)

    def news(self, **kw):
        return news_what_if(self.res, **kw)

    def shadow(self, day):
        return shadow_table(self.res, day)

    def shadow_series(self, issuer):
        return shadow_rating_series(self.res, issuer)

    def portfolio(self, holdings, day, redemption_frac=0.0):
        return portfolio_valuation(self.res, holdings, day, redemption_frac, carry=self.carry)

    def laundering(self, holdings):
        return volatility_laundering(self.res, holdings, self.carry)

    def default_portfolio(self, n: int = 12) -> list:
        """A sample 'credit risk fund': the lowest-rated, least liquid active bonds."""
        day = self.last_day
        cands = [b for b in self.market.bonds if b.maturity > self.market.dates[day]]
        rt = self.res.rating_hist[self.res.fit_end]
        cands.sort(key=lambda b: (-rt[self.res.issuer_index[b.issuer]], b.issue_size_cr))
        out, seen = [], set()
        for b in cands:
            if b.issuer in seen:
                continue
            seen.add(b.issuer)
            # deterministic sizing (str hash() is salted per process - not reproducible)
            out.append({"isin": b.isin, "face_cr": float(5 + sum(map(ord, b.isin)) % 20)})
            if len(out) >= n:
                break
        return out
