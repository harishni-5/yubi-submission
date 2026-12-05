import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("TRUEMARK_LLM_PROVIDER", "offline")  # tests never hit the network

from truemark.data.simulator import SimConfig, simulate_market  # noqa: E402
from truemark.model.engine import MarkEngine  # noqa: E402


@pytest.fixture(scope="session")
def small_market():
    return simulate_market(SimConfig(seed=11, n_issuers=14, n_days=220))


@pytest.fixture(scope="session")
def small_result(small_market):
    return MarkEngine().run(small_market)


@pytest.fixture(scope="session")
def medium_result():
    """Out-of-sample seed never used during development of the defaults."""
    m = simulate_market(SimConfig(seed=4242, n_issuers=40, n_days=450))
    return MarkEngine().run(m)
