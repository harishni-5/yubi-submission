"""Risk-free zero curve (Nelson-Siegel), annually compounded zero rates."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NelsonSiegel:
    beta0: float = 0.068   # long-run level (approx. Indian 10y G-sec)
    beta1: float = -0.008  # slope (short end below long end)
    beta2: float = 0.004   # curvature
    tau: float = 2.0

    def zero(self, t):
        """Annually-compounded zero rate for maturity ``t`` years (array ok)."""
        t = np.maximum(np.asarray(t, dtype=float), 1e-6)
        x = t / self.tau
        f1 = (1 - np.exp(-x)) / x
        f2 = f1 - np.exp(-x)
        return self.beta0 + self.beta1 * f1 + self.beta2 * f2

    def shifted(self, bp: float) -> "NelsonSiegel":
        """Parallel shift in basis points."""
        return NelsonSiegel(self.beta0 + bp / 1e4, self.beta1, self.beta2, self.tau)

    def to_dict(self) -> dict:
        return {"beta0": self.beta0, "beta1": self.beta1, "beta2": self.beta2, "tau": self.tau}

    @staticmethod
    def fit(tenors, yields, tau: float = 2.0) -> "NelsonSiegel":
        """Least-squares fit of betas for a fixed tau (linear in betas)."""
        t = np.maximum(np.asarray(tenors, dtype=float), 1e-6)
        x = t / tau
        f1 = (1 - np.exp(-x)) / x
        f2 = f1 - np.exp(-x)
        A = np.column_stack([np.ones_like(t), f1, f2])
        b, *_ = np.linalg.lstsq(A, np.asarray(yields, dtype=float), rcond=None)
        return NelsonSiegel(float(b[0]), float(b[1]), float(b[2]), tau)
