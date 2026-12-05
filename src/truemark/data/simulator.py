"""Synthetic illiquid credit market with known ground truth.

Real Indian corporate-bond tick data is not freely redistributable, and - more
importantly - real data never reveals the *true* fair value of a bond that did
not trade. A simulator with a latent truth is the only way to measure whether
an uncertainty model is honest. The generator is a structural factor model
calibrated to stylised facts of the Indian market:

* log-spread  L_j(t) = M(t) + F_sector(t) + U_issuer(t) + c_bond + b*log(T/3)
* most bonds trade rarely (Poisson intensity scales with issue size);
  many never trade in a given month (SEBI "non-traded" securities);
* small trades are noisier (retail / odd-lot prints), with Student-t tails;
* a small share of prints are off-market outliers (fat-finger / window-dressing /
  manipulation) - the engine must not be dragged by them;
* a sector stress event (IL&FS / NBFC 2018-style) with volatility clustering;
* a few issuers deteriorate gradually, while agency ratings lag and then
  cut by several notches at once (as happened with IL&FS / DHFL).

Every random draw comes from a single seeded ``numpy.random.Generator`` so a
scenario is bit-for-bit reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from ..bondmath import Bond, NelsonSiegel, dirty_price_from_spread, yield_from_dirty_price
from .schema import RATING_SCALE, GroundTruth, MarketData, RatingAction, Trade

SECTORS = ("NBFC", "Housing Finance", "Infrastructure", "Power", "Real Estate", "Manufacturing", "Telecom")
_NAMES = (
    "Saffron", "Meridian", "Kaveri", "Indus", "Vasundhara", "Sahyadri", "Nilgiri", "Deccan",
    "Aravalli", "Coromandel", "Malabar", "Konkan", "Narmada", "Tapti", "Satpura", "Godavari",
    "Brahmaputra", "Chola", "Vindhya", "Shivalik", "Kalinga", "Magadh", "Avadh", "Mewar",
    "Kutch", "Thar", "Sundarban", "Palghat", "Nalanda", "Hampi", "Ajanta", "Konark",
    "Sarayu", "Pench", "Kanha", "Tadoba", "Periyar", "Chilika", "Dhauli", "Lonar",
)
_SUFFIX = {
    "NBFC": ("Capital", "Fincorp", "Microfinance"),
    "Housing Finance": ("Housing Finance", "Home Loans"),
    "Infrastructure": ("Infra Projects", "Roadways", "Ports"),
    "Power": ("Power", "Renewables", "Energy"),
    "Real Estate": ("Realty", "Developers", "Estates"),
    "Manufacturing": ("Steel", "Polymers", "Auto Components", "Cements"),
    "Telecom": ("Telecom", "Networks"),
}


@dataclass
class SimConfig:
    seed: int = 7
    n_issuers: int = 48
    n_days: int = 500
    start: date = date(2024, 1, 1)
    outlier_rate: float = 0.02          # share of prints that are off-market
    liquidity_scale: float = 1.0        # multiplies trade intensity
    stress_event: bool = True
    n_distressed: int = 3
    noise_scale: float = 1.0


def _true_rating_curve(notch):
    """Log-spread (bps) by rating notch used *only* by the simulator."""
    n = np.asarray(notch, dtype=float)
    return np.log(55.0) + 0.235 * n + 0.004 * n ** 2


def _nearest_notch(log_s):
    grid = _true_rating_curve(np.arange(len(RATING_SCALE) - 1))  # exclude D
    return int(np.argmin(np.abs(grid - log_s)))


def business_days(start: date, n: int) -> list:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def simulate_market(cfg: SimConfig | None = None) -> MarketData:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    n_days = cfg.n_days
    dates = business_days(cfg.start, n_days)

    # ---------------------------------------------------------------- curve
    b0, b1, b2 = 0.069, -0.009, 0.004
    curves = []
    for _ in range(n_days):
        curves.append(NelsonSiegel(round(b0, 10), round(b1, 10), round(b2, 10), 2.0))
        b0 += rng.normal(0, 0.00018) + 0.002 * (0.069 - b0) / 50
        b1 += rng.normal(0, 0.00012)
        b2 += rng.normal(0, 0.00010)

    # ---------------------------------------------------------------- issuers
    sectors = list(SECTORS)
    n_iss = cfg.n_issuers
    names = list(_NAMES)
    rng.shuffle(names)
    issuers, iss_sector, iss_notch0 = [], [], []
    used = set()
    for i in range(n_iss):
        sec = sectors[i % len(sectors)] if i < len(sectors) else sectors[int(rng.integers(len(sectors)))]
        base = names[i % len(names)]
        suffix = _SUFFIX[sec][int(rng.integers(len(_SUFFIX[sec])))]
        nm = f"{base} {suffix}"
        k = 2
        while nm in used:
            nm = f"{base} {suffix} {k}"
            k += 1
        used.add(nm)
        issuers.append(nm)
        iss_sector.append(sec)
        # rating distribution skewed to high grade, like the Indian market
        iss_notch0.append(int(min(11, rng.choice(12, p=_rating_mix()))))

    # ---------------------------------------------------------------- factors
    M = np.zeros(n_days)
    F = np.zeros((n_days, len(sectors)))
    U = np.zeros((n_days, n_iss))
    U[0] = _true_rating_curve(iss_notch0) + rng.normal(0, 0.12, n_iss)
    stress_sector = "NBFC" if cfg.stress_event else None
    stress_day = int(0.58 * n_days) if cfg.stress_event else None
    s_idx = sectors.index("NBFC")
    sigma_f = np.full(len(sectors), 0.0045)
    distressed = []
    if cfg.n_distressed:
        cand = [i for i in range(n_iss) if iss_notch0[i] >= 2]
        rng.shuffle(cand)
        for i in cand[: cfg.n_distressed]:
            start = int(rng.uniform(0.30, 0.65) * n_days)
            length = int(rng.uniform(90, 150))
            distressed.append((i, start, length))
    kappa = 1.0 / 250.0
    for t in range(1, n_days):
        M[t] = M[t - 1] + rng.normal(0, 0.0035)
        vol = sigma_f.copy()
        if stress_day is not None and stress_day <= t < stress_day + 60:
            vol[s_idx] *= 3.0
        F[t] = F[t - 1] + rng.normal(0, vol)
        if stress_day is not None and t == stress_day:
            F[t, s_idx] += 0.32
        if stress_day is not None and stress_day + 60 <= t < stress_day + 200:
            F[t, s_idx] -= 0.16 / 140.0
        U[t] = U[t - 1] + kappa * (U[0] - U[t - 1]) + rng.normal(0, 0.0065, n_iss)
        for i, st, ln in distressed:
            if st <= t < st + ln:
                U[t, i] += 0.011
    sec_of_iss = np.array([sectors.index(s) for s in iss_sector])
    issuer_level = M[:, None] + F[:, sec_of_iss] + U  # log bps @ 3y

    # ---------------------------------------------------------------- bonds
    bonds, bond_iss, c_bond = [], [], []
    for i in range(n_iss):
        nb = int(rng.choice([1, 2, 3, 4], p=[0.35, 0.35, 0.2, 0.1]))
        for j in range(nb):
            tenor = float(rng.uniform(2.3, 10.0))
            age = float(rng.uniform(0.2, 4.0))
            issue = cfg.start - timedelta(days=int(age * 365))
            mat = cfg.start + timedelta(days=int(tenor * 365))
            freq = int(rng.choice([1, 2, 4, 12], p=[0.6, 0.2, 0.12, 0.08]))
            size = float(np.exp(rng.normal(np.log(250), 1.0)))
            size = float(np.clip(size, 10, 3000))
            approx_y = 0.069 + np.exp(issuer_level[0, i]) / 1e4
            coupon = round(float(np.round((approx_y + rng.normal(0, 0.004)) * 400) / 400), 6)
            callable_ = rng.random() < 0.12
            calls = ()
            if callable_ and tenor > 4:
                cd = cfg.start + timedelta(days=int((tenor - 2) * 365))
                calls = ((cd, 100.0),)
            isin = f"INE{i:03d}{'ABCDEFGHJK'[j]}{int(rng.integers(10, 99))}{j}{int(rng.integers(10, 99))}"[:12]
            isin = isin.ljust(12, "0")
            bonds.append(Bond(
                isin=isin, issuer=issuers[i], coupon=coupon, maturity=mat, issue_date=issue,
                frequency=freq, daycount="ACT/365F", sector=iss_sector[i],
                rating=RATING_SCALE[iss_notch0[i]], issue_size_cr=round(size, 2),
                call_schedule=calls,
            ))
            bond_iss.append(i)
            # liquidity premium: smaller issues trade cheaper
            c_bond.append(0.06 * np.log(500.0 / size) + rng.normal(0, 0.04))
    n_b = len(bonds)
    bond_iss = np.array(bond_iss)
    c_bond = np.array(c_bond)
    b_term = 0.12

    log_spread = np.zeros((n_days, n_b))
    for t in range(n_days):
        tau = np.array([max((b.maturity - dates[t]).days / 365.0, 0.05) for b in bonds])
        log_spread[t] = issuer_level[t, bond_iss] + c_bond + b_term * np.log(tau / 3.0)

    # ---------------------------------------------------------------- ratings
    ratings = [RatingAction(0, issuers[i], RATING_SCALE[iss_notch0[i]]) for i in range(n_iss)]
    cur = list(iss_notch0)
    next_review = rng.integers(120, 260, n_iss)
    breach_days = np.zeros(n_iss, dtype=int)
    pending = {}
    for t in range(1, n_days):
        for i in range(n_iss):
            implied = _nearest_notch(float(np.mean(issuer_level[max(0, t - 40):t + 1, i] - M[max(0, t - 40):t + 1])))
            if implied >= cur[i] + 3:
                breach_days[i] += 1
            else:
                breach_days[i] = 0
            if breach_days[i] == 25 and i not in pending:
                pending[i] = t + int(rng.integers(10, 40))
            if pending.get(i) == t:
                cur[i] = min(implied + int(rng.integers(0, 2)), len(RATING_SCALE) - 2)
                ratings.append(RatingAction(t, issuers[i], RATING_SCALE[cur[i]]))
                pending.pop(i)
                next_review[i] = t + int(rng.integers(120, 260))
            elif t == next_review[i]:
                step = int(np.clip(implied - cur[i], -1, 1))
                if step:
                    cur[i] += step
                    ratings.append(RatingAction(t, issuers[i], RATING_SCALE[cur[i]]))
                next_review[i] = t + int(rng.integers(120, 260))
    ratings.sort(key=lambda r: (r.day, r.issuer))

    # ---------------------------------------------------------------- trades
    trades = []
    tid = 0
    sizes = np.array([b.issue_size_cr for b in bonds])
    lam = cfg.liquidity_scale * 0.03 * (sizes / 250.0) ** 0.75
    dormant = rng.random(n_b) < 0.12          # bonds that almost never print
    lam = np.where(dormant, lam * 0.03, lam)
    lam = np.clip(lam, 0.0002, 0.6)
    for t in range(n_days):
        mult = np.ones(n_b)
        if stress_day is not None and stress_day <= t < stress_day + 40:
            mult[np.array([b.sector == stress_sector for b in bonds])] = 1.8
        hit = rng.random(n_b) < lam * mult
        for j in np.flatnonzero(hit):
            b = bonds[j]
            if b.maturity <= dates[t] + timedelta(days=30):
                continue
            size = float(np.clip(np.exp(rng.normal(np.log(4.0), 1.3)), 0.1, 200.0))
            outlier = bool(rng.random() < cfg.outlier_rate)
            if outlier:
                size = float(rng.uniform(0.1, 1.0))
                eps = float(rng.choice([-1, 1]) * rng.uniform(0.45, 1.1))
            else:
                sd = cfg.noise_scale * (0.012 + 0.035 / np.sqrt(size))
                eps = float(sd * rng.standard_t(5) / np.sqrt(5 / 3))
            ls = log_spread[t, j] + eps
            s = float(np.exp(ls) / 1e4)
            dirty = dirty_price_from_spread(b, dates[t], s, curves[t])
            clean = dirty - b.accrued(dates[t])
            ytm = yield_from_dirty_price(b, dates[t], dirty)
            trades.append(Trade(tid, t, b.isin, round(clean, 4), round(ytm, 6), round(size, 3), outlier))
            tid += 1

    truth = GroundTruth(
        log_spread=log_spread,
        issuer_log_spread=issuer_level,
        distressed_issuers=[issuers[i] for i, _, _ in distressed],
        stress_sector=stress_sector,
        stress_day=stress_day,
    )
    return MarketData(dates=dates, bonds=bonds, curves=curves, trades=trades, ratings=ratings,
                      truth=truth, name=f"sim-seed{cfg.seed}", seed=cfg.seed)


def _rating_mix():
    p = np.array([10, 9, 10, 9, 9, 8, 7, 6, 5, 4, 3, 2], dtype=float)
    return p / p.sum()
