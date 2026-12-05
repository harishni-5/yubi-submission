"""Online conformal calibration (Adaptive Conformal Inference).

The Kalman filter supplies the *shape* of the predictive distribution
(mean mu and scale sqrt(S)). Model misspecification (fat tails, wrong noise
variance, regime shifts) makes Gaussian intervals over- or under-cover. We
fix coverage non-parametrically:

1. Every trade, *before* it updates the model, yields a standardised
   non-conformity score z = (y - mu) / sqrt(S). This is strictly
   out-of-sample (the trade was not used to form mu or S).
2. The interval at level 1-alpha is mu + sqrt(S) * [Q_lo, Q_hi], where Q are
   empirical quantiles of recent scores with the finite-sample correction
   ceil((n+1)(1-a))/n (split-conformal; Vovk et al., 2005).
3. Exchangeability fails under regime change, so the working miscoverage
   alpha_t is adapted online (Gibbs & Candes, 2021, "ACI"):
       alpha_{t+1} = alpha_t + gamma * (alpha - err_t)
   which guarantees |mean(err) - alpha| <= (max(alpha_1, 1-alpha_1)+gamma)/(gamma*T)
   for *any* sequence of scores, i.e. long-run coverage even adversarially.

Intervals are asymmetric (separate lower/upper quantiles) because credit
spreads gap wider far more violently than they tighten.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

DEFAULT_LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)


@dataclass
class ConformalSnapshot:
    levels: tuple
    q_lo: np.ndarray   # standardised lower multipliers (negative)
    q_hi: np.ndarray   # standardised upper multipliers (positive)
    alpha_t: np.ndarray
    n_scores: int


class AdaptiveConformal:
    def __init__(self, levels=DEFAULT_LEVELS, gamma: float = 0.01, window: int = 800,
                 min_scores: int = 40, warm_inflation: float = 1.5):
        self.levels = tuple(levels)
        self.alpha = np.array([1 - lv for lv in self.levels])
        self.alpha_t = self.alpha.copy()
        self.gamma = gamma
        self.scores = deque(maxlen=window)
        self.min_scores = min_scores
        self.warm_inflation = warm_inflation
        self.n_seen = 0
        self.n_err = np.zeros(len(self.levels))

    # ------------------------------------------------------------------
    def quantiles(self) -> tuple:
        n = len(self.scores)
        if n < self.min_scores:
            zq = norm.ppf(1 - self.alpha_t / 2) * self.warm_inflation
            return -zq, zq
        s = np.sort(np.fromiter(self.scores, dtype=float, count=n))
        lo, hi = np.empty(len(self.levels)), np.empty(len(self.levels))
        for k, a in enumerate(self.alpha_t):
            a = float(np.clip(a, 1e-4, 0.999))
            # finite-sample corrected ranks
            r_hi = int(np.ceil((n + 1) * (1 - a / 2))) - 1
            r_lo = int(np.floor((n + 1) * (a / 2))) - 1
            hi[k] = s[min(max(r_hi, 0), n - 1)] if r_hi < n else s[-1] * 1.25 + 0.5
            lo[k] = s[min(max(r_lo, 0), n - 1)] if r_lo >= 0 else s[0] * 1.25 - 0.5
        # guarantee lo <= 0 <= hi and nesting across levels
        lo = np.minimum(lo, -1e-6)
        hi = np.maximum(hi, 1e-6)
        order = np.argsort(self.levels)
        lo[order] = np.minimum.accumulate(lo[order])
        hi[order] = np.maximum.accumulate(hi[order])
        return lo, hi

    def observe(self, z: float) -> np.ndarray:
        """Record a new out-of-sample score; returns per-level miss indicators."""
        lo, hi = self.quantiles()
        err = ((z < lo) | (z > hi)).astype(float)
        self.alpha_t = self.alpha_t + self.gamma * (self.alpha - err)
        self.alpha_t = np.clip(self.alpha_t, 1e-4, 0.999)
        self.scores.append(float(z))
        self.n_seen += 1
        self.n_err += err
        return err

    def snapshot(self) -> ConformalSnapshot:
        lo, hi = self.quantiles()
        return ConformalSnapshot(self.levels, lo.copy(), hi.copy(), self.alpha_t.copy(), len(self.scores))

    def percentile(self, z: float) -> float:
        """Empirical CDF of the score distribution at z (used by quote checker)."""
        n = len(self.scores)
        if n < self.min_scores:
            return float(norm.cdf(z / self.warm_inflation))
        s = np.fromiter(self.scores, dtype=float, count=n)
        return float((np.sum(s < z) + 0.5 * np.sum(s == z) + 0.5) / (n + 1))
