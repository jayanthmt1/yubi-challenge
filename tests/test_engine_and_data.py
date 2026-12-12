"""Daily-adjusted ranges, pricing from CSV files, and bad-input handling."""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from illiquid import conformal as cf
from illiquid import data_io, engine, features, page, real_data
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
    assert (valued.lending_value >= valued.price_low_90).all() and (valued.lending_value <= valued.price).all()
    assert valued.haircut_pct.median() > 0  # overvaluing costs more, so lend below the point estimate


def test_dearer_mistakes_mean_bigger_haircuts(folder, valued):
    cautious = engine.value_market(data_io.load_market(folder), c_over=20.0)
    assert cautious.haircut_pct.mean() > valued.haircut_pct.mean()


@pytest.mark.parametrize("c_over", [0.2, 1.0, 5.0, 10.0, 200.0])
def test_lending_value_is_always_in_order_with_the_ranges(small_features, c_over):
    q = 1 / (1 + c_over)
    eng = engine.fit(small_features, 80, q, seed=0)
    rows = small_features[small_features.anchor.notna() & (small_features.day >= 64)]
    p = eng.predict(rows)
    eng.online["tau"] = {g: path + 1.0 for g, path in eng.online["tau"].items()}  # push it absurdly far out
    lend, r = eng.lending_spread(p, rows), eng.intervals(p, rows)
    if c_over == 5.0:  # 5/6 point: between the 75% and 90% points
        assert (lend >= r[0.5][1]).all() and (lend <= r[0.2][1]).all()
    if c_over == 0.2:  # valuing low is the costly mistake, so the 1/6 point
        assert (lend >= r[0.2][0]).all() and (lend <= r[0.5][0]).all()
    if c_over == 200.0:  # beyond the widest range: never less cautious than it
        assert (lend >= r[0.05][1]).all()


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


# ---- starting point and real trades
def test_forecast_starts_from_the_bonds_own_last_trade_moved_with_its_peers(small_features):
    f = small_features[small_features.never_traded == 0].dropna(subset=["anchor", "last_spread"])
    np.testing.assert_allclose(f.anchor, f.last_spread + f.peer_move, atol=1e-12)


def test_never_traded_bond_starts_from_its_issuer_or_rating_group(small_features):
    f = small_features[(small_features.never_traded == 1) & small_features.index_level.notna()]
    assert len(f) and (f.silence == features.SILENCE[2]).all()
    np.testing.assert_allclose(f.anchor, f.index_level + f.issuer_basis.fillna(0), atol=1e-12)


def test_real_data_score_hand_example():
    # traded at 200bp, duration 5. Model 210 -> values 0.5 too low (cost 1). Last trade 180 -> 1.0 too high (cost 5)
    r = pd.DataFrame(dict(bond=[1], actual=[200.0], model=[210.0], last_trade=[180.0], last_trade_moved_with_peers=[190.0],
                          lend=[220.0], lo=[190.0], hi=[230.0], lo_frozen=[205.0], hi_frozen=[215.0], duration=[5.0]))
    s = real_data.score(r, 1.0, 5.0)
    assert s["loss_model"] == pytest.approx(0.5) and s["loss_last_trade"] == pytest.approx(5.0) and s["loss_lend"] == pytest.approx(1.0)
    assert (s["error_model"], s["error_last_trade"], s["coverage"], s["coverage_frozen"]) == (10, 20, 1, 0)


def test_shipped_real_data_is_complete():
    names = [p.name[:-10] for p in Path("data/real").glob("*_bonds.csv")]
    assert len(names) == 6
    for n in names:
        bonds, trades, _ = real_data.load(Path("data/real"), n)
        assert len(bonds) == 2000 and trades.bond_id.isin(bonds.bond_id).all()
        assert trades.day.between(0, real_data.N_DAYS - 1).all() and trades.observed_spread.notna().all()
        assert not trades.duplicated(["day", "bond_id"]).any()


def test_tiny_rounding_noise_in_a_price_does_not_change_the_answer(folder, valued, tmp_path):
    for n in ("bonds", "curve"):
        (tmp_path / f"{n}.csv").write_text((folder / f"{n}.csv").read_text())
    t = pd.read_csv(folder / "trades.csv")
    t["clean_price"] += np.random.default_rng(0).normal(0, 1e-13, len(t))
    t.to_csv(tmp_path / "trades.csv", index=False)
    pd.testing.assert_frame_equal(engine.value_market(data_io.load_market(tmp_path)), valued, check_exact=True)


def test_page_is_self_contained_and_text_cannot_break_out(valued):
    bad = valued.copy()
    bad["bond_id"] = bad.bond_id.astype(object)
    bad.loc[0, "bond_id"] = "</script><img src=x onerror=alert(1)>"
    bad.loc[1, ["price", "lending_value"]] = np.nan
    html = page.render(bad, 1.0, 5.0)
    assert html.count("</script>") == 1 and "<img" not in html and "NaN" not in html and "__DATA__" not in html
    assert "http" not in html  # nothing is loaded from outside
