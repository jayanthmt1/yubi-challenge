import numpy as np
import pytest

from illiquid import decision


def test_critical_fractile_formula():
    assert decision.critical_fractile(1, 5) == pytest.approx(1 / 6)
    assert decision.critical_fractile(3, 1) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        decision.critical_fractile(0, 1)


def test_loss_hand_example():
    # lend 102 on true 100: over by 2 -> 5*2 = 10 ; lend 97 on true 100: under by 3 -> 1*3 = 3
    assert decision.loss(102, 100) == pytest.approx(10.0)
    assert decision.loss(97, 100) == pytest.approx(3.0)
    assert decision.loss(100, 100) == 0.0


def test_quantile_minimises_expected_loss():
    rng = np.random.default_rng(0)
    V = rng.normal(100, 2, size=200_000)
    grid = np.linspace(95, 105, 201)
    best = grid[np.argmin([decision.loss(g, V).mean() for g in grid])]
    assert best == pytest.approx(np.quantile(V, decision.critical_fractile(1, 5)), abs=0.1)


def test_policy_table_and_reduction():
    V = np.array([100.0, 100.0])
    tab = decision.policy_table(V, {"x": np.array([101.0, 99.0])})
    assert tab["x"]["mean_loss"] == pytest.approx((5 + 1) / 2)
    assert tab["x"]["overvalue_rate"] == 0.5
    assert decision.pct_reduction(1.0, 4.0) == pytest.approx(75.0)
