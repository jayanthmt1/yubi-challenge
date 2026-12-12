"""The fast pricer must give the same answers as the one-bond-at-a-time reference."""
from datetime import date, timedelta

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from illiquid import features, model, pricing

CURVE = (0.072, -0.010, 0.005, 2.0)

rows = st.tuples(st.floats(0, 0.15), st.sampled_from((1, 2, 4)), st.integers(40, 9000), st.floats(0, 0.999), st.floats(-0.02, 0.5))


@settings(max_examples=150, deadline=None)
@given(st.lists(rows, min_size=1, max_size=8))
def test_batch_matches_the_reference(cases):
    issue = date(2015, 1, 31)
    bonds = [pricing.Bond(c, f, issue, issue + timedelta(days=life)) for c, f, life, _, _ in cases]
    when = [issue + timedelta(days=int(life * share)) for _, _, life, share, _ in cases]
    spread = np.array([c[4] for c in cases])
    ids, days, curves = np.arange(len(cases)), [d.toordinal() for d in when], np.tile(CURVE, (len(cases), 1))
    batch = pricing.BatchPricer(bonds)
    want = [pricing.clean_price(b, d, CURVE, s) for b, d, s in zip(bonds, when, spread)]
    got = batch.clean_prices(ids, days, curves, spread)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-10)
    back = batch.spreads(ids, days, curves, want)
    np.testing.assert_allclose(batch.clean_prices(ids, days, curves, back), want, rtol=0, atol=1e-9)


def test_rows_with_no_answer_are_nan_and_do_not_disturb_others():
    b = pricing.Bond(0.08, 2, date(2020, 1, 1), date(2030, 1, 1))
    good, day = date(2024, 5, 5), [date(2024, 5, 5), date(2019, 1, 1), date(2030, 1, 1), date(2024, 5, 5), date(2024, 5, 5)]
    got = pricing.BatchPricer([b]).spreads([0] * 5, [d.toordinal() for d in day], np.tile(CURVE, (5, 1)), [99.0, 99.0, 99.0, -4.0, 1e6])
    assert np.isnan(got[1:]).all()  # before issue, at maturity, negative price, absurd price
    assert abs(got[0] - pricing.spread_from_clean_price(b, good, CURVE, 99.0)) < 1e-11


def test_blocks_do_not_change_the_answer(monkeypatch):
    b = pricing.Bond(0.08, 4, date(2020, 1, 1), date(2030, 1, 1))
    args = ([0] * 50, np.arange(50) + date(2023, 1, 1).toordinal(), np.tile(CURVE, (50, 1)), np.linspace(80, 110, 50))
    whole = pricing.BatchPricer([b]).spreads(*args)
    monkeypatch.setattr(pricing, "CHUNK", 7)
    np.testing.assert_allclose(pricing.BatchPricer([b]).spreads(*args), whole, atol=1e-12)


def test_parallel_training_is_repeatable(small_features):
    f = small_features.dropna(subset=["anchor"])
    fit = lambda: model.fit_quantile_models(f[features.FEATURES], (f.y - f.anchor).to_numpy(), [0.1, 0.5, 0.9], seed=0)
    a, b = fit(), fit()
    assert list(a) == [0.1, 0.5, 0.9] and all(a[q].model_to_string() == b[q].model_to_string() for q in a)
