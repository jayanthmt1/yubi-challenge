import math

import numpy as np
import pytest

from illiquid import conformal as cf


def test_conformal_rank_hand_example():
    scores = [5, 1, 4, 2, 3, 9, 8, 7, 6]  # n = 9 -> sorted 1..9
    # alpha=0.2: k = ceil(10 * 0.8) = 8 -> 8th smallest
    assert cf.conformal_quantile(scores, 0.2) == 8
    # alpha=0.5: k = ceil(10 * 0.5) = 5
    assert cf.conformal_quantile(scores, 0.5) == 5
    # alpha=0.1: k = ceil(10 * 0.9) = 9 -> the max (float noise must not push to 10)
    assert cf.conformal_quantile(scores, 0.1) == 9


def test_inf_when_too_few_points():
    assert cf.conformal_quantile([1, 2, 3], 0.1) == math.inf  # k = ceil(4*0.9) = 4 > 3
    assert cf.conformal_quantile([], 0.5) == math.inf


def test_quantile_monotone_in_confidence():
    s = np.random.default_rng(0).normal(size=200)
    qs = [cf.conformal_quantile(s, a) for a in (0.5, 0.2, 0.1, 0.05)]
    assert qs == sorted(qs)


def test_cqr_score_signs():
    assert cf.cqr_scores(1.0, 2.0, 1.5) == pytest.approx(-0.5)  # inside -> negative
    assert cf.cqr_scores(1.0, 2.0, 2.5) == pytest.approx(0.5)
    assert cf.cqr_scores(1.0, 2.0, 0.25) == pytest.approx(0.75)


def test_mondrian_fallback_below_30():
    rng = np.random.default_rng(1)
    scores = rng.normal(size=100)
    groups = np.array(["a"] * 70 + ["b"] * 29 + ["c"] * 1)
    offs = cf.group_offsets(scores, groups, 0.1)
    assert offs["a"][1] == "group" and offs["b"][1] == "pooled" and offs["c"][1] == "pooled"
    assert offs["b"][0] == offs[cf.POOLED][0]
    assert offs["a"][0] == cf.conformal_quantile(scores[:70], 0.1)
    assert cf.offsets_for(["a", "zzz"], offs)[1] == offs[cf.POOLED][0]  # unseen group -> pooled
    offs30 = cf.group_offsets(scores, np.array(["a"] * 70 + ["b"] * 30), 0.1)
    assert offs30["b"][1] == "group"  # exactly 30 is enough


def test_coverage_on_exchangeable_data():
    # y ~ N(0,1) iid; any fixed interval, calibrated by CQR, must cover ~ 1 - alpha on average.
    rng = np.random.default_rng(3)
    for alpha in (0.5, 0.2, 0.1):
        covs = []
        for _ in range(300):
            ycal, ytest = rng.normal(size=100), rng.normal(size=400)
            q = cf.conformal_quantile(cf.cqr_scores(-0.3, 0.3, ycal), alpha)
            covs.append(np.mean((ytest >= -0.3 - q) & (ytest <= 0.3 + q)))
        # theory: coverage in [1 - alpha, 1 - alpha + 1/(n+1)]
        assert 1 - alpha - 0.01 <= np.mean(covs) <= 1 - alpha + 0.02


def test_widen_contains_median_and_never_inverts():
    lo, med, hi = np.array([1.0, 1.0]), np.array([2.0, 2.0]), np.array([3.0, 3.0])
    l2, h2 = cf.widen(lo, med, hi, np.array([0.5, -5.0]))  # second row: CQR would shrink past the median
    assert np.all(l2 <= med) and np.all(med <= h2)
    assert l2[0] == 0.5 and h2[0] == 3.5


def test_nested_intervals_higher_confidence_never_narrower():
    rng = np.random.default_rng(5)
    base = rng.normal(size=50)
    raw = {a: (base - rng.uniform(0, 1, 50), base + rng.uniform(0, 1, 50)) for a in (0.5, 0.2, 0.1, 0.05)}
    out = cf.nest_intervals(raw)
    alphas = sorted(out, reverse=True)  # narrow -> wide
    for a, b in zip(alphas, alphas[1:]):
        assert np.all(out[b][0] <= out[a][0]) and np.all(out[b][1] >= out[a][1])


def test_price_interval_flips_spread_ends():
    price = lambda s: 100 - 500 * np.asarray(s)  # any decreasing function
    p_lo, p_hi = cf.spread_to_price_interval(np.array([0.01]), np.array([0.03]), price)
    assert p_lo[0] == pytest.approx(85.0) and p_hi[0] == pytest.approx(95.0) and p_lo < p_hi


def test_one_sided_offset_hits_target_quantile():
    # decision quantile at level tau: offset = ceil((n+1)*tau)-th smallest residual, i.e. alpha = 1 - tau
    rng = np.random.default_rng(9)
    tau, hits = 5 / 6, []
    for _ in range(300):
        ycal, ytest = rng.normal(size=120), rng.normal(size=400)
        off = cf.conformal_quantile(ycal - 0.0, 1 - tau)  # model prediction fixed at 0
        hits.append(np.mean(ytest <= off))
    assert tau - 0.01 <= np.mean(hits) <= tau + 0.02
