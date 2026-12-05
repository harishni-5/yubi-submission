"""Unit + property tests for deterministic bond mathematics."""
from datetime import date

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from truemark.bondmath import (Bond, NelsonSiegel, add_months, clean_price_from_yield, dirty_price_from_spread,
                               dirty_price_from_yield, price_spread_interval, risk_measures, spread_from_dirty_price,
                               year_fraction, yield_from_clean_price, yield_from_dirty_price)


# ----------------------------------------------------------------- day counts
def test_act365f_and_act360():
    assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), "ACT/365F") == pytest.approx(1.0)
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/365F") == pytest.approx(366 / 365)
    assert year_fraction(date(2024, 1, 1), date(2024, 7, 1), "ACT/360") == pytest.approx(182 / 360)


def test_30_360_us_vs_european_month_end():
    # US: d1=31 -> 30; d2=31 -> 30 only if d1>=30
    assert year_fraction(date(2024, 1, 31), date(2024, 3, 31), "30/360") == pytest.approx(60 / 360)
    assert year_fraction(date(2024, 1, 15), date(2024, 3, 31), "30/360") == pytest.approx(76 / 360)
    assert year_fraction(date(2024, 1, 15), date(2024, 3, 31), "30E/360") == pytest.approx(75 / 360)


def test_act_act_isda_spans_leap_year():
    yf = year_fraction(date(2023, 7, 1), date(2024, 7, 1), "ACT/ACT")
    assert yf == pytest.approx(184 / 365 + 182 / 366)


def test_daycount_aliases_and_rejection():
    assert year_fraction(date(2024, 1, 1), date(2024, 2, 1), "Actual/365") == pytest.approx(31 / 365)
    with pytest.raises(ValueError):
        year_fraction(date(2024, 1, 1), date(2024, 2, 1), "BUS/252")


@given(st.dates(date(2000, 1, 1), date(2060, 1, 1)), st.dates(date(2000, 1, 1), date(2060, 1, 1)),
       st.sampled_from(["ACT/365F", "ACT/360", "30/360", "30E/360", "ACT/ACT"]))
def test_year_fraction_antisymmetric(d1, d2, conv):
    assert year_fraction(d1, d2, conv) == pytest.approx(-year_fraction(d2, d1, conv))


def test_add_months_end_of_month_clamp():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)
    assert add_months(date(2024, 3, 31), -6) == date(2023, 9, 30)


# ----------------------------------------------------------------- instruments
def bond(**kw):
    base = dict(isin="T", issuer="I", coupon=0.08, maturity=date(2030, 6, 30), issue_date=date(2020, 6, 30),
                frequency=2)
    base.update(kw)
    return Bond(**base)


def test_invalid_bonds_rejected():
    with pytest.raises(ValueError):
        bond(frequency=3)
    with pytest.raises(ValueError):
        bond(maturity=date(2019, 1, 1))
    with pytest.raises(ValueError):
        bond(coupon=5.0)  # 500% - almost certainly a percent/decimal mix-up


def test_par_bond_prices_at_par_street_convention():
    b = bond(coupon=0.08, frequency=2, daycount="30/360")
    s = date(2021, 6, 30)  # coupon date -> no accrued
    assert b.accrued(s) == 0.0
    assert clean_price_from_yield(b, s, 0.08, "street") == pytest.approx(100.0, abs=1e-9)


def test_zero_coupon_closed_form():
    b = bond(coupon=0.0, maturity=date(2030, 1, 1), issue_date=date(2020, 1, 1))
    s = date(2025, 1, 1)
    t = (b.maturity - s).days / 365
    assert dirty_price_from_yield(b, s, 0.07) == pytest.approx(100 / 1.07 ** t, rel=1e-12)
    assert b.accrued(s) == 0.0


def test_clean_plus_accrued_is_dirty_and_accrued_bounded():
    b = bond()
    for s in (date(2024, 8, 15), date(2024, 12, 29), date(2025, 1, 1)):
        acc = b.accrued(s)
        assert 0 <= acc <= 100 * b.coupon / b.frequency + 1e-9
        assert clean_price_from_yield(b, s, 0.09) + acc == pytest.approx(dirty_price_from_yield(b, s, 0.09))


def test_cash_flows_sum_and_short_first_stub():
    b = bond(issue_date=date(2024, 3, 10), maturity=date(2026, 6, 30))
    cfs = b.cash_flows(date(2024, 3, 10))
    assert cfs[-1][0] == b.maturity
    assert cfs[0][1] < 4.0  # short first coupon (Mar 10 -> Jun 30) is prorated
    assert sum(a for _, a in cfs) == pytest.approx(100 + cfs[0][1] + 4.0 * (len(cfs) - 1))


@settings(max_examples=150, deadline=None)
@given(y=st.floats(-0.02, 0.6), cpn=st.floats(0.0, 0.2), freq=st.sampled_from([1, 2, 4, 12]),
       years=st.integers(1, 25), conv=st.sampled_from(["xirr", "street"]))
def test_price_yield_round_trip(y, cpn, freq, years, conv):
    b = bond(coupon=round(cpn, 4), frequency=freq, maturity=date(2025 + years, 3, 15), issue_date=date(2023, 3, 15))
    s = date(2024, 11, 7)
    p = clean_price_from_yield(b, s, y, conv)
    assert yield_from_clean_price(b, s, p, conv) == pytest.approx(y, abs=1e-9)


@settings(max_examples=80, deadline=None)
@given(s1=st.floats(-0.01, 0.3), ds=st.floats(1e-4, 0.3))
def test_price_strictly_decreasing_in_spread(s1, ds):
    b = bond(call_schedule=((date(2028, 6, 30), 100.0),))
    c = NelsonSiegel()
    s = date(2024, 2, 1)
    assert dirty_price_from_spread(b, s, s1 + ds, c) < dirty_price_from_spread(b, s, s1, c)


def test_spread_round_trip_and_interval_map():
    b = bond()
    c = NelsonSiegel()
    s = date(2024, 2, 1)
    p = dirty_price_from_spread(b, s, 0.0234, c)
    assert spread_from_dirty_price(b, s, p, c) == pytest.approx(0.0234, abs=1e-11)
    lo, hi = price_spread_interval(b, s, 0.02, 0.03, c)
    assert lo < hi
    assert hi == pytest.approx(dirty_price_from_spread(b, s, 0.02, c) - b.accrued(s))
    with pytest.raises(ValueError):
        price_spread_interval(b, s, 0.03, 0.02, c)


def test_callable_le_bullet_le_puttable():
    c = NelsonSiegel()
    s = date(2024, 2, 1)
    plain = bond(coupon=0.12)
    call = bond(coupon=0.12, call_schedule=((date(2027, 6, 30), 100.0),))
    put = bond(coupon=0.04, put_schedule=((date(2027, 6, 30), 100.0),))
    plain_low = bond(coupon=0.04)
    assert dirty_price_from_spread(call, s, 0.01, c) <= dirty_price_from_spread(plain, s, 0.01, c) + 1e-12
    assert dirty_price_from_spread(put, s, 0.01, c) >= dirty_price_from_spread(plain_low, s, 0.01, c) - 1e-12


def test_price_bounded_by_undiscounted_flows_for_positive_rates():
    b = bond()
    s = date(2024, 2, 1)
    total = sum(a for _, a in b.cash_flows(s))
    assert 0 < dirty_price_from_yield(b, s, 0.001) < total


def test_risk_measures_consistent():
    b = bond()
    c = NelsonSiegel()
    s = date(2024, 2, 1)
    rm = risk_measures(b, s, 0.02, c)
    assert 0 < rm.modified_duration < rm.macaulay_duration <= (b.maturity - s).days / 365
    assert rm.convexity > 0
    # first-order prediction close to full revaluation for 1bp
    y = rm.ytm
    dp = dirty_price_from_yield(b, s, y + 1e-4) - rm.dirty
    assert dp == pytest.approx(-rm.dv01, rel=1e-3)


def test_nelson_siegel_fit_recovers_parameters():
    true = NelsonSiegel(0.07, -0.01, 0.005, 2.0)
    t = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 30])
    fit = NelsonSiegel.fit(t, true.zero(t), tau=2.0)
    assert np.allclose([fit.beta0, fit.beta1, fit.beta2], [0.07, -0.01, 0.005], atol=1e-10)


def test_bad_price_inputs_raise():
    b = bond()
    s = date(2024, 2, 1)
    with pytest.raises(ValueError):
        yield_from_dirty_price(b, s, -5)
    with pytest.raises(ValueError):
        yield_from_dirty_price(b, s, 1e9)
