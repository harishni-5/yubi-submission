"""System invariants of the valuation engine (the 'non-negotiables').

I1  Determinism            same data + params -> bit-identical marks
I2  Causality              marks on day t are unchanged by any data after t
I3  Bounded influence      one off-market print moves a mark by a bounded amount
I4  Interval ordering      lo99 <= lo90 <= lo50 <= median <= hi50 <= hi90 <= hi99 (price space)
I5  Honest staleness       with no new information, uncertainty never shrinks
I6  Order invariance       (linear filter) same-day prints commute
I7  Finite outputs         no NaN/inf for any active bond on any day
I8  Calibration            out-of-sample coverage consistent with nominal on an unseen seed
I9  Abstention             zero-evidence instruments get grade E / wide bands, never false precision
I10 Portfolio coherence    correlated NAV sigma between independent and comonotone bounds
"""
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from truemark.analytics.portfolio import portfolio_valuation
from truemark.analytics.scenarios import price_new_bond, stress_test
from truemark.analytics.investor import quote_check, dispute_arbiter
from truemark.bondmath import Bond, NelsonSiegel, dirty_price_from_spread
from truemark.data.schema import MarketData, RatingAction, Trade
from truemark.data.simulator import SimConfig, simulate_market
from truemark.model.conformal import AdaptiveConformal
from truemark.model.engine import EngineParams, MarkEngine


def _truncate(m: MarketData, last_day: int) -> MarketData:
    return MarketData(dates=m.dates[:last_day + 1], bonds=m.bonds, curves=m.curves[:last_day + 1],
                      trades=[t for t in m.trades if t.day <= last_day],
                      ratings=[r for r in m.ratings if r.day <= last_day], name="trunc")


def test_I1_determinism(small_market, small_result):
    r2 = MarkEngine().run(small_market)
    assert np.array_equal(small_result.mu, r2.mu, equal_nan=True)
    assert np.array_equal(small_result.var, r2.var, equal_nan=True)
    assert np.array_equal(small_result.q_hi, r2.q_hi)
    # simulator determinism too
    a = simulate_market(SimConfig(seed=3, n_issuers=6, n_days=130))
    b = simulate_market(SimConfig(seed=3, n_issuers=6, n_days=130))
    assert [t.clean_price for t in a.trades] == [t.clean_price for t in b.trades]


def test_I2_causality_no_lookahead(small_market, small_result):
    p = small_result.params            # freeze hyper-params: compare the filter itself
    full = MarkEngine(p).run(small_market, calibrate=False)
    cut = 150
    # prior regression uses the first fit_fraction of history -> same window in both
    assert full.fit_end == int(p.fit_fraction * len(small_market.dates))
    part_p = replace(p, fit_fraction=full.fit_end / (cut + 1) + 1e-9)
    part = MarkEngine(part_p).run(_truncate(small_market, cut), calibrate=False)
    assert part.fit_end == full.fit_end
    np.testing.assert_allclose(part.mu[:cut + 1], full.mu[:cut + 1], rtol=0, atol=1e-10)
    np.testing.assert_allclose(part.var[:cut + 1], full.var[:cut + 1], rtol=0, atol=1e-12)


def _inject(m: MarketData, isin: str, day: int, price: float, size: float) -> MarketData:
    tid = max(t.trade_id for t in m.trades) + 1
    trades = sorted(m.trades + [Trade(tid, day, isin, price, 0.0, size)], key=lambda t: (t.day, t.trade_id))
    return MarketData(dates=m.dates, bonds=m.bonds, curves=m.curves, trades=trades, ratings=m.ratings, name="inj")


def test_I3_bounded_influence_of_off_market_print(small_market, small_result):
    p = small_result.params
    day = 180
    j = int(np.nanargmin(small_result.var[day]))   # a well-evidenced bond
    b = small_market.bonds[j]
    fair = dirty_price_from_spread(b, small_market.dates[day], np.exp(small_result.mu[day - 1, j]) / 1e4,
                                   small_market.curves[day]) - b.accrued(small_market.dates[day])
    m2 = _inject(small_market, b.isin, day, round(fair * 0.85, 4), 0.2)   # 15% fat-finger print
    robust = MarkEngine(p).run(m2, calibrate=False)
    naive = MarkEngine(replace(p, gate_k=1e9, flag_k=1e9, cusum_h=1e9)).run(m2, calibrate=False)
    base = MarkEngine(p).run(small_market, calibrate=False)
    move_robust = abs(np.exp(robust.mu[day, j]) - np.exp(base.mu[day, j]))
    move_naive = abs(np.exp(naive.mu[day, j]) - np.exp(base.mu[day, j]))
    assert move_robust < 0.25 * move_naive
    # theoretical bound: |dmu| <= gate_k * sqrt(HPH) * sqrt(HPH)/sqrt(S) <= gate_k * sqrt(var)
    assert abs(robust.mu[day, j] - base.mu[day, j]) <= p.gate_k * np.sqrt(base.var[day - 1, j] + 1e-3) + 1e-9
    rec = [r for r in robust.records if r.trade_id == max(t.trade_id for t in m2.trades)][0]
    assert rec.flagged


def test_I4_interval_ordering_everywhere(small_result):
    r = small_result
    m = r.market
    for day in range(5, len(m.dates), 23):
        for j, b in enumerate(m.bonds):
            if not r.active(j, day):
                continue
            v = r.valuation(b.isin, day, levels=(0.5, 0.9, 0.99), with_risk=False)
            B = v["bands"]
            seq = [B["99"]["price_lo"], B["90"]["price_lo"], B["50"]["price_lo"], v["clean_price"],
                   B["50"]["price_hi"], B["90"]["price_hi"], B["99"]["price_hi"]]
            assert all(a <= c + 1e-9 for a, c in zip(seq, seq[1:])), (b.isin, day, seq)
            assert B["90"]["trade_price_lo"] <= B["90"]["price_lo"] + 1e-9  # print band >= fair band


def _toy_market(n_days=60, trade_days=range(0, 10)):
    start = date(2024, 1, 1)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    b = Bond("TOY000000001", "Toy Issuer", 0.09, date(2030, 1, 1), date(2022, 1, 1), 1, sector="NBFC", rating="A")
    curve = NelsonSiegel()
    trades = []
    for k, d in enumerate(trade_days):
        p = dirty_price_from_spread(b, dates[d], 0.02, curve) - b.accrued(dates[d])
        trades.append(Trade(k, d, b.isin, round(p, 4), 0.0, 5.0))
    return MarketData(dates=dates, bonds=[b], curves=[curve] * n_days, trades=trades,
                      ratings=[RatingAction(0, "Toy Issuer", "A")], name="toy")


def test_I5_uncertainty_grows_without_information():
    m = _toy_market()
    r = MarkEngine(replace(EngineParams(), fit_fraction=0.5)).run(m, calibrate=False)
    v = r.var[:, 0]
    assert np.all(np.diff(v[10:]) >= -1e-15)          # no prints after day 9 -> monotone
    assert v[-1] > v[10]
    # and the mark is near the printed level
    assert np.exp(r.mu[9, 0]) == pytest.approx(200, rel=0.1)


def test_I6_same_day_order_invariance_linear_filter(small_market):
    p = replace(EngineParams(), gate_k=1e9, flag_k=1e9, cusum_h=1e9)
    by_day = {}
    for t in small_market.trades:
        by_day.setdefault(t.day, []).append(t)
    shuffled, tid = [], 0
    rng = np.random.default_rng(0)
    for d in sorted(by_day):
        ts = by_day[d][:]
        rng.shuffle(ts)
        for t in ts:
            shuffled.append(Trade(tid, t.day, t.isin, t.clean_price, t.ytm, t.size_cr))
            tid += 1
    m2 = MarketData(dates=small_market.dates, bonds=small_market.bonds, curves=small_market.curves,
                    trades=shuffled, ratings=small_market.ratings, name="shuf")
    a = MarkEngine(p).run(small_market, calibrate=False)
    b = MarkEngine(p).run(m2, calibrate=False)
    np.testing.assert_allclose(a.mu, b.mu, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(a.var, b.var, atol=1e-10, equal_nan=True)


def test_I7_finite_outputs_and_matured_status(small_result):
    r = small_result
    act = np.array([[r.active(j, t) for j in range(r.mu.shape[1])] for t in range(r.mu.shape[0])])
    assert np.all(np.isfinite(r.mu[act])) and np.all(r.var[act] > 0)
    assert np.all(np.isfinite(r.q_lo)) and np.all(r.q_lo < 0) and np.all(r.q_hi > 0)


def test_I8_out_of_sample_calibration_on_unseen_seed(medium_result):
    from truemark.evaluation.benchmark import run_benchmark
    rep = run_benchmark(medium_result, include_gbm=False, ablations=False)
    cov = {c["level"]: c["conformal_coverage"] for c in rep["calibration"]}
    n = rep["n_test_trades"]
    for lv, c in cov.items():
        se = np.sqrt(lv * (1 - lv) / n)
        assert abs(c - lv) < max(4 * se, 0.03), (lv, c, n)
    tm = rep["next_trade"]["TrueMark (robust Kalman + ACI)"]["mae_bps"]
    stale = rep["next_trade"]["Last-trade carry (stale mark)"]["mae_bps"]
    assert tm < stale
    assert rep["latent_truth"]["truemark_mae_bps"] < rep["latent_truth"]["stale_mark_mae_bps"]


def test_I9_abstention_for_zero_evidence_instrument(small_result):
    r = small_result
    day = len(r.market.dates) - 1
    newb = Bond("NEW000000001", "Never Seen Ltd", 0.11, r.market.dates[day] + timedelta(days=5 * 365),
                r.market.dates[day], 1)
    unknown = price_new_bond(r, day, newb, issuer=None, sector=None, rating=None)
    known_isin = r.market.bonds[int(np.nanargmin(r.var[day]))].isin
    known = r.valuation(known_isin, day)
    assert unknown["log_spread_sd"] > 3 * known["log_spread_sd"]
    w_unknown = unknown["bands"]["90"][1] - unknown["bands"]["90"][0]
    assert w_unknown > known["width_90_pts"]


def test_I10_portfolio_sigma_bounds(small_result):
    r = small_result
    day = len(r.market.dates) - 1
    hold = [{"isin": b.isin, "face_cr": 10.0} for b in r.market.bonds if b.maturity > r.market.dates[day]][:8]
    out = portfolio_valuation(r, hold, day)
    assert out["sd_cr"] <= out["sd_if_perfectly_correlated_cr"] + 1e-9
    assert out["band90_cr"][0] < out["fair_value_cr"] < out["band90_cr"][1]


# ----------------------------------------------------------------- conformal layer
def test_aci_coverage_iid_and_under_regime_shift():
    rng = np.random.default_rng(1)
    for scale_after in (1.0, 3.0):           # 3x variance jump mid-stream (model under-states risk)
        ac = AdaptiveConformal(levels=(0.9,), gamma=0.01, window=500)
        miss = []
        for t in range(6000):
            z = rng.standard_t(4) * (scale_after if t > 3000 else 1.0)
            miss.append(ac.observe(z)[0])
        tail = np.mean(miss[3500:])
        assert abs(tail - 0.10) < 0.02, (scale_after, tail)


def test_aci_long_run_guarantee_adversarial():
    """Gibbs & Candes bound: |mean err - alpha| <= (max(a1,1-a1)+gamma)/(gamma*T)."""
    ac = AdaptiveConformal(levels=(0.9,), gamma=0.02, window=200)
    T = 4000
    errs = []
    for t in range(T):
        z = 50.0 if (t // 97) % 2 else -0.1 * (t % 13)   # deliberately nasty sequence
        errs.append(ac.observe(z)[0])
    bound = (max(0.1, 0.9) + 0.02) / (0.02 * T)
    assert abs(np.mean(errs) - 0.1) <= bound + 0.01


# ----------------------------------------------------------------- analytics sanity
def test_stress_zero_shock_is_identity_and_rates_up_price_down(small_result):
    r = small_result
    day = len(r.market.dates) - 1
    isin = next(b.isin for j, b in enumerate(r.market.bonds) if r.active(j, day))
    z = stress_test(r, isin, day)
    assert z["pnl_pts"] == pytest.approx(0.0, abs=1e-12)
    up = stress_test(r, isin, day, rate_shift_bp=100)
    assert up["pnl_pts"] < 0
    dn = stress_test(r, isin, day, issuer_notches=2)
    assert dn["stressed_spread_bps"] > dn["base_spread_bps"]


def test_quote_at_fair_is_fair_and_dispute_consistent(small_result):
    r = small_result
    day = len(r.market.dates) - 1
    isin = next(b.isin for j, b in enumerate(r.market.bonds) if r.active(j, day))
    v = r.valuation(isin, day)
    q = quote_check(r, isin, day, price=v["clean_price"], size_cr=5)
    assert q["verdict"].startswith("FAIR")
    assert 0.3 < q["percentile_spread"] < 0.7
    rich = quote_check(r, isin, day, price=v["bands"]["99"]["trade_price_hi"] + 1.0, size_cr=5)
    assert rich["tone"] == "bad"
    d = dispute_arbiter(r, isin, day, [{"label": "fair", "price": v["clean_price"]},
                                        {"label": "far", "price": v["bands"]["99"]["price_hi"] + 2}])
    assert d["marks"][0]["inside_90"] and not d["marks"][1]["inside_90"]
