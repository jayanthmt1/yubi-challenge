"""Daily-adjusted ranges, pricing from CSV files, and bad-input handling."""
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from illiquid import conformal as cf
from illiquid import data_io, engine, features
from illiquid.simulate import make_market


# ---- daily adjustment
def test_tracker_hand_example():
    # past scores have std 1; start offset 0; alpha 0.5. Day 1 misses (5 > 0) -> +0.5; day 2 inside -> -0.5
    path = cf.track_offsets([-1, 1, 5, 0], [0, 0, 1, 2], ["a"] * 4, 0.5, {"a": (0.0, "group")}, 1, 4)["a"]
    assert path.tolist() == [0, 0, 0.5, 0.0, 0.0]


def test_tracker_never_sees_today_or_later():
    rng = np.random.default_rng(0)
    s, d, g = rng.normal(size=400), np.repeat(np.arange(40), 10), np.array(["a"] * 400)
    start = cf.group_offsets(s[d < 20], g[d < 20], 0.1)
    s2 = s.copy()
    s2[d >= 30] += 100
    p1, p2 = (cf.track_offsets(x, d, g, 0.1, start, 20, 40)["a"] for x in (s, s2))
    assert np.array_equal(p1[:31], p2[:31]) and not np.array_equal(p1[31:], p2[31:])


def test_tracker_regains_coverage_after_a_shift_where_frozen_offset_fails():
    rng = np.random.default_rng(1)
    d, g = np.repeat(np.arange(140), 40), np.array(["a"] * 5600)
    s = np.abs(rng.normal(size=5600)) * np.where(d >= 60, 2.0, 1.0)  # errors double on day 60
    start = cf.group_offsets(s[d < 50], g[d < 50], 0.1)
    path = cf.track_offsets(s, d, g, 0.1, start, 50, 140)["a"]
    late = d >= 90  # daily steps are limited: a doubling takes ~20-30 days, a tripling 40+
    assert np.mean(s[late] <= start["a"][0]) < 0.75
    assert np.mean(s[late] <= path[d[late]]) == pytest.approx(0.9, abs=0.03)


# ---- pricing from files
@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    out = tmp_path_factory.mktemp("market")
    data_io.write_market(make_market(5, n_bonds=80, n_days=120), out)
    return out


@pytest.fixture(scope="module")
def valued(folder):
    return engine.value_market(data_io.load_market(folder))


def test_csv_round_trip_recovers_the_market(folder):
    sim, m = make_market(5, n_bonds=80, n_days=120), data_io.load_market(folder)
    want = sim.trades[sim.trades.day < 119].reset_index(drop=True)  # last curve date = valuation day
    assert np.allclose(m.trades.observed_spread, want.observed_spread, atol=1e-9)
    f = features.build_features(m.bonds, m.trades, m.n_days, base_date=m.base_date)
    g = features.build_features(sim.bonds, want, 119)
    np.testing.assert_allclose(f[["tenor", "last_spread", "peer_move"]], g[["tenor", "last_spread", "peer_move"]], atol=1e-8)


def test_valuation_invariants(valued):
    assert len(valued) == 80 and (valued.status == "OK").all()
    assert (valued.price_low_90 <= valued.price).all() and (valued.price <= valued.price_high_90).all()
    assert (valued.lending_value > 0).all()
    assert valued.haircut_pct.median() > 0  # overvaluing costs more, so lend below the point estimate


def test_dearer_mistakes_mean_bigger_haircuts(folder, valued):
    cautious = engine.value_market(data_io.load_market(folder), c_over=20.0)
    assert cautious.haircut_pct.mean() > valued.haircut_pct.mean()


def test_trades_on_the_valuation_day_are_not_used(folder, valued, tmp_path):
    for n in ("bonds", "curve"):
        (tmp_path / f"{n}.csv").write_text((folder / f"{n}.csv").read_text())
    t = pd.read_csv(folder / "trades.csv")
    last = pd.read_csv(folder / "curve.csv").date.max()
    t.loc[t.date == last, "clean_price"] -= 10
    t.to_csv(tmp_path / "trades.csv", index=False)
    pd.testing.assert_frame_equal(engine.value_market(data_io.load_market(tmp_path)), valued)


def test_matured_bond_and_never_traded_bond(folder, tmp_path):
    for n in ("curve", "trades"):
        (tmp_path / f"{n}.csv").write_text((folder / f"{n}.csv").read_text())
    b = pd.read_csv(folder / "bonds.csv")
    extra = b.iloc[[0, 1]].assign(bond_id=["DEAD", "NEW"])
    extra.loc[extra.bond_id == "DEAD", ["issue_date", "maturity_date"]] = ["2020-01-01", "2024-02-01"]
    pd.concat([b, extra]).to_csv(tmp_path / "bonds.csv", index=False)
    out = engine.value_market(data_io.load_market(tmp_path)).set_index("bond_id")
    assert out.loc["DEAD", "status"] == "NOT_LIVE" and math.isnan(out.loc["DEAD", "price"])
    new = out.loc["NEW"]
    assert new.status == "OK" and math.isnan(new.days_since_last_trade) and new.price_low_90 < new.price < new.price_high_90


@pytest.mark.parametrize("file, column, value, message", [
    ("bonds", "rating", "CCC", "bonds.csv line 2: rating must be one of"),
    ("bonds", "coupon", "-0.05", "bonds.csv line 2: coupon must be >= 0"),
    ("bonds", "maturity_date", "soon", "bonds.csv line 2: bad maturity_date"),
    ("trades", "clean_price", "nan", "trades.csv line 2: bad clean_price"),
    ("trades", "clean_price", "-4", "trades.csv line 2: price"),
    ("trades", "bond_id", "ghost", "trades.csv line 2: bond_id is not in bonds.csv"),
    ("trades", "date", "2031-01-01", "trades.csv line 2: date is outside curve.csv"),
    ("curve", "tau", "0", "curve.csv line 2: tau must be positive"),
])
def test_bad_input_is_rejected_with_its_line(folder, tmp_path, file, column, value, message):
    for n in data_io.COLUMNS:
        df = pd.read_csv(folder / f"{n}.csv", dtype=str)
        if n == file:
            df.loc[0, column] = value
        df.to_csv(tmp_path / f"{n}.csv", index=False)
    with pytest.raises(ValueError, match=message.replace(".", r"\.")):
        data_io.load_market(tmp_path)


def test_too_few_trades_is_an_error_not_a_guess(folder, tmp_path):
    for n in data_io.COLUMNS:
        df = pd.read_csv(folder / f"{n}.csv")
        (df.iloc[:20] if n == "trades" else df).to_csv(tmp_path / f"{n}.csv", index=False)
    with pytest.raises(ValueError, match="not enough trades"):
        engine.value_market(data_io.load_market(tmp_path))


def test_cli_reports_bad_folder_without_a_traceback(tmp_path):
    r = subprocess.run([sys.executable, "-m", "illiquid", "value", "--data", str(tmp_path)], capture_output=True, text=True,
                       env={"PYTHONPATH": "src"})
    assert r.returncode == 2 and r.stderr.startswith("error:") and "Traceback" not in r.stderr
