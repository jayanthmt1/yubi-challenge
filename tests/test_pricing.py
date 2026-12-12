import math
from datetime import date, timedelta

import pytest
from hypothesis import given, settings, strategies as st

from illiquid import curve, pricing
from illiquid.pricing import Bond

PARAMS = (0.072, -0.010, 0.005, 2.0)
BOND = Bond(coupon=0.08, frequency=2, issue_date=date(2023, 1, 15), maturity_date=date(2028, 7, 15))


def test_ns_curve_finite_at_zero_and_continuous():
    y0 = curve.ns_yield(0.0, *PARAMS)
    assert float(y0) == pytest.approx(PARAMS[0] + PARAMS[1], abs=1e-6)  # limit t->0 is b0 + b1
    assert float(curve.ns_yield(1e-6, *PARAMS)) == pytest.approx(float(y0), abs=1e-6)
    assert float(curve.ns_yield(1e-12, *PARAMS)) == pytest.approx(float(y0), abs=1e-6)
    assert float(curve.ns_yield(50.0, *PARAMS)) == pytest.approx(PARAMS[0], abs=0.01)  # long end -> b0


def test_price_strictly_decreasing_in_spread():
    d = date(2024, 3, 1)
    prices = [pricing.clean_price(BOND, d, PARAMS, s) for s in (-0.01, 0.0, 0.005, 0.02, 0.1)]
    assert all(a > b for a, b in zip(prices, prices[1:]))


def test_dirty_equals_clean_plus_accrued():
    d = date(2024, 3, 1)
    dirty = pricing.dirty_price(BOND, d, PARAMS, 0.01)
    assert dirty == pytest.approx(pricing.clean_price(BOND, d, PARAMS, 0.01) + pricing.accrued(BOND, d))


def test_accrued_zero_on_coupon_date_then_grows_and_resets():
    assert pricing.accrued(BOND, date(2024, 1, 15)) == 0.0
    a1, a2 = pricing.accrued(BOND, date(2024, 2, 15)), pricing.accrued(BOND, date(2024, 5, 15))
    assert 0 < a1 < a2
    assert a1 == pytest.approx(100 * 0.08 * 31 / 365)  # ACT/365F
    assert pricing.accrued(BOND, date(2024, 7, 14)) > a2  # day before next coupon: near peak
    assert pricing.accrued(BOND, date(2024, 7, 15)) == 0.0  # resets


def test_cashflows_hand_example():
    b = Bond(0.10, 1, date(2023, 6, 1), date(2025, 6, 1))
    t, cf = pricing.cashflows(b, date(2024, 6, 1))  # coupon paid today is excluded
    assert list(cf) == [110.0]
    assert t[0] == pytest.approx(365 / 365)


def test_dirty_price_hand_example_flat_curve():
    # one annual coupon + principal 366 days out (2024 is a leap year), flat 7.2% curve, spread 1%
    b = Bond(0.072, 1, date(2024, 1, 1), date(2025, 1, 1))
    flat = (0.072, 0.0, 0.0, 2.0)
    expected = 107.2 * math.exp(-(0.072 + 0.01) * 366 / 365)
    assert pricing.dirty_price(b, date(2024, 1, 1), flat, 0.01) == pytest.approx(expected)


@settings(max_examples=60, deadline=None)
@given(coupon=st.floats(0.0, 0.15), freq=st.sampled_from([1, 2, 4]), years=st.floats(0.3, 15.0),
       s=st.floats(-0.01, 0.30), off=st.integers(0, 120))
def test_spread_round_trip(coupon, freq, years, s, off):
    val = date(2024, 1, 1) + timedelta(days=off)
    bond = Bond(coupon, freq, date(2023, 1, 1), date(2024, 1, 1) + timedelta(days=int(years * 365) + 200))
    price = pricing.clean_price(bond, val, PARAMS, s)
    assert pricing.spread_from_clean_price(bond, val, PARAMS, price) == pytest.approx(s, abs=1e-8)


def test_unbracketed_price_raises():
    with pytest.raises(ValueError, match="not bracketed"):
        pricing.spread_from_clean_price(BOND, date(2024, 3, 1), PARAMS, 5.0)


def test_input_validation():
    with pytest.raises(ValueError):
        Bond(-0.01, 2, date(2023, 1, 1), date(2028, 1, 1))
    with pytest.raises(ValueError):
        Bond(0.05, 3, date(2023, 1, 1), date(2028, 1, 1))
    with pytest.raises(ValueError):  # maturity before valuation date
        pricing.dirty_price(BOND, date(2029, 1, 1), PARAMS, 0.01)
    with pytest.raises(ValueError):
        pricing.cashflows(BOND, BOND.maturity_date)
