"""Hierarchical dynamic credit-factor model, filtered with a robust Kalman filter.

State vector x (all in log-spread units, spreads in bps):

    [ m | f_1..f_K | u_1..u_N | c_1..c_M | b ]
      market  sectors  issuers   bonds      term slope

Observation of bond j (issuer i, sector k, remaining tenor T) from one print:

    y = log(spread_bps) = m + f_k + u_i + c_j + b * log(T/3) + eps,
    eps ~ N(0, R(size)),   R(size) = theta_r * (r0^2 + r1^2 / size_cr)

Factors follow random walks (Q diagonal, per business day). Bond offsets c_j
(liquidity / covenant premia) are almost static. The key property for
*illiquid* assets: a bond that never trades still gets a posterior through
its issuer, sector and market factors, and its variance grows honestly with
time since informative evidence (no "stale mark" false precision).

Robustness: innovations beyond ``gate_k`` standard deviations are
down-weighted (Huber-type variance inflation), which bounds the influence of
any single print to at most gate_k * |P H| / sqrt(S) in state space - a
provable bound tested in ``tests/test_invariants.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class UpdateResult:
    mu: float
    S: float
    z: float
    weight: float
    dx: np.ndarray


class CreditStateSpace:
    def __init__(self, n_sectors: int, n_issuers: int, n_bonds: int):
        self.K, self.N, self.M = n_sectors, n_issuers, n_bonds
        self.n = 1 + n_sectors + n_issuers + n_bonds + 1
        self.x = np.zeros(self.n)
        self.P = np.zeros((self.n, self.n))
        self.q = np.zeros(self.n)

    # index helpers ---------------------------------------------------
    def i_mkt(self) -> int:
        return 0

    def i_sec(self, k: int) -> int:
        return 1 + k

    def i_iss(self, i: int) -> int:
        return 1 + self.K + i

    def i_bond(self, j: int) -> int:
        return 1 + self.K + self.N + j

    def i_term(self) -> int:
        return self.n - 1

    def bond_h(self, j: int, k: int, i: int, log_tenor_rel: float):
        idx = np.array([0, 1 + k, 1 + self.K + i, 1 + self.K + self.N + j, self.n - 1])
        coef = np.array([1.0, 1.0, 1.0, 1.0, log_tenor_rel])
        return idx, coef

    def issuer_h(self, k: int, i: int):
        idx = np.array([0, 1 + k, 1 + self.K + i])
        return idx, np.ones(3)

    # filter primitives ----------------------------------------------
    def predict(self, steps: float = 1.0) -> None:
        if steps > 0:
            self.P[np.diag_indices(self.n)] += self.q * steps

    def predictive(self, idx, coef) -> tuple:
        mu = float(coef @ self.x[idx])
        var = float(coef @ self.P[np.ix_(idx, idx)] @ coef)
        return mu, max(var, 1e-12)

    def update(self, idx, coef, y: float, R: float, gate_k: float | None = 3.0) -> UpdateResult:
        PH = self.P[:, idx] @ coef
        mu = float(coef @ self.x[idx])
        HPH = float(coef @ PH[idx])
        S = HPH + R
        v = y - mu
        z = v / np.sqrt(S)
        w = 1.0
        S_eff = S
        if gate_k is not None and abs(z) > gate_k:
            w = (gate_k / abs(z)) ** 2
            S_eff = S / w
        K = PH / S_eff
        dx = K * v
        self.x += dx
        # covariance update consistent with the effective (inflated) noise
        self.P -= np.outer(K, PH)
        self.P = 0.5 * (self.P + self.P.T)
        return UpdateResult(mu, S, z, w, dx)

    def inflate(self, i_state: int, var: float) -> None:
        self.P[i_state, i_state] += var

    def batch_predictive(self, IDX: np.ndarray, COEF: np.ndarray) -> tuple:
        """Vectorised predictive means/variances for many bonds at once."""
        mu = np.einsum("mk,mk->m", COEF, self.x[IDX])
        Psub = self.P[IDX[:, :, None], IDX[:, None, :]]
        var = np.einsum("mi,mij,mj->m", COEF, Psub, COEF)
        return mu, np.maximum(var, 1e-12)
