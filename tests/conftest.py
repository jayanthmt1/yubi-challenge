import pytest

from illiquid import features
from illiquid.simulate import make_market


@pytest.fixture(scope="session")
def small_market():
    return make_market(seed=7, n_bonds=60, n_days=80)


@pytest.fixture(scope="session")
def small_features(small_market):
    m = small_market
    return features.build_features(m.bonds, m.trades, m.n_days)
