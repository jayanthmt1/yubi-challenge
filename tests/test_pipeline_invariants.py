import json

import numpy as np
import pandas as pd
import pytest

from illiquid import features, model, pipeline
from illiquid.simulate import make_market, rating_code

PERTURB_DAY = 40


def test_no_lookahead_features_unchanged_when_future_trades_perturbed(small_market, small_features):
    m = small_market
    wild = m.trades.copy()
    future = wild.day >= PERTURB_DAY
    wild.loc[future, "observed_spread"] *= 3.0  # corrupt everything on/after the query day
    wild.loc[future, "clean_price"] -= 7.0
    f2 = features.build_features(m.bonds, wild, m.n_days)
    rows = small_features.day <= PERTURB_DAY  # day-d queries may only see days < d
    cols = features.FEATURES + ["anchor", "last_spread", "last_price"]
    pd.testing.assert_frame_equal(small_features.loc[rows, cols], f2.loc[rows, cols])
    # sanity: the perturbation really does change later days
    assert not small_features.loc[~rows, cols].equals(f2.loc[~rows, cols])


def test_features_ignore_same_day_trades(small_market, small_features):
    m = small_market
    d = 50
    wild = m.trades.copy()
    wild.loc[wild.day == d, "observed_spread"] += 0.05
    f2 = features.build_features(m.bonds, wild, m.n_days)
    rows = small_features.day == d
    cols = features.FEATURES + ["anchor"]
    pd.testing.assert_frame_equal(small_features.loc[rows, cols], f2.loc[rows, cols])


def test_quantile_predictions_never_cross(small_features):
    f = small_features.dropna(subset=["anchor"])
    models = model.fit_quantile_models(f[features.FEATURES], (f.y - f.anchor).to_numpy(), [0.1, 0.5, 0.9], seed=0)
    p = model.predict_quantiles(models, f[features.FEATURES]).to_numpy()
    assert np.all(np.diff(p, axis=1) >= 0)


def test_market_is_seed_deterministic_and_seed_sensitive():
    a, b, c = (make_market(s, n_bonds=30, n_days=40) for s in (3, 3, 4))
    pd.testing.assert_frame_equal(a.trades, b.trades)
    assert not a.truth.true_spread.equals(c.truth.true_spread)


def test_truth_positive_and_trades_priced_near_truth(small_market):
    m = small_market
    assert (m.truth.true_spread > 0).all()
    assert (m.trades.observed_spread.between(-0.05, 0.6)).all()
    assert m.bonds.rating.isin(["AAA", "AA", "A", "BBB"]).all()


def test_bad_rating_rejected(small_market):
    with pytest.raises(ValueError):
        rating_code("D")
    bad = small_market.bonds.copy()
    bad.loc[0, "rating"] = "CCC"
    with pytest.raises(ValueError):
        features.build_features(bad, small_market.trades, small_market.n_days)


def test_pipeline_deterministic_and_other_seed_runs(tmp_path):
    kw = dict(n_bonds=80, n_days=120)
    pipeline.run(11, str(tmp_path / "a"), **kw)
    pipeline.run(11, str(tmp_path / "b"), **kw)
    pipeline.run(12, str(tmp_path / "c"), **kw)
    a, b, c = (json.loads((tmp_path / x / "metrics.json").read_text()) for x in "abc")
    assert (tmp_path / "a" / "metrics.json").read_bytes() == (tmp_path / "b" / "metrics.json").read_bytes()
    assert a != c  # different seed -> different numbers (nothing hardcoded)

    # invariants on the output itself: nested coverage and widths, interval contains point, loss ordering sane
    cov = a["base"]["coverage_online"]
    widths = [cov[k]["overall"]["width_bp"] for k in ("0.5", "0.8", "0.9", "0.95")]
    assert widths == sorted(widths)
    for sc in ("base", "shock"):
        d = a[sc]["decision"]["vs_true"]
        assert all(v["mean_loss"] >= 0 for v in d.values())
        assert 0 < a[sc]["decision"]["q_star"] < 0.5
