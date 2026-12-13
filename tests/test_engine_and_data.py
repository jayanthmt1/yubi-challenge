"""Daily-adjusted ranges, pricing from CSV files, and bad-input handling."""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from illiquid import conformal as cf
from illiquid import data_io, engine, features, page, pricing, real_data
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


@pytest.mark.parametrize("c_over", [0.2, 1.0, 5.0, 10.0])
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


def test_cost_ratio_beyond_the_data_is_an_error_not_a_huge_haircut(folder):
    m = data_io.load_market(folder)
    with pytest.raises(ValueError, match="not enough trades for this cost ratio"):
        engine.value_market(m, c_over=5000.0)
    assert engine.value_market(m, c_over=10.0).haircut_pct.max() < 20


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
    ("bonds", "coupon", "8.5", "bonds.csv line 2: coupon must be a fraction"),
    ("bonds", "maturity_date", "soon", "bonds.csv line 2: bad maturity_date"),
    ("trades", "clean_price", "nan", "trades.csv line 2: bad clean_price"),
    ("trades", "clean_price", "-4", "trades.csv line 2: price"),
    ("trades", "bond_id", "ghost", "trades.csv line 2: bond_id is not in bonds.csv"),
    ("trades", "date", "2031-01-01", "trades.csv line 2: date is outside curve.csv"),
    ("curve", "tau", "0", "curve.csv line 2: tau must be positive"),
])
def test_bad_input_is_rejected_with_its_line(folder, tmp_path, file, column, value, message):
    for n in ("bonds", "trades", "curve"):
        df = pd.read_csv(folder / f"{n}.csv", dtype=str)
        if n == file:
            df.loc[0, column] = value
        df.to_csv(tmp_path / f"{n}.csv", index=False)
    with pytest.raises(ValueError, match=message.replace(".", r"\.")):
        data_io.load_market(tmp_path)


def test_too_few_trades_is_an_error_not_a_guess(folder, tmp_path):
    for n in ("bonds", "trades", "curve"):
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
    r = pd.DataFrame(dict(bond=[1], actual=[200.0], model=[210.0], last_trade=[180.0], last_trade_moved_with_peers=[190.0], last_trade_haircut=[195.0],
                          lend=[220.0], lo=[190.0], hi=[230.0], lo_frozen=[205.0], hi_frozen=[215.0], duration=[5.0]))
    s = real_data.score(r, 1.0, 5.0)
    assert s["loss_model"] == pytest.approx(0.5) and s["loss_last_trade"] == pytest.approx(5.0) and s["loss_lend"] == pytest.approx(1.0)
    assert s["loss_last_trade_haircut"] == pytest.approx(1.25)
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


def test_bonds_trading_below_the_curve_still_get_a_real_range(folder, tmp_path):
    """Rates jump but quoted prices do not, so spreads turn negative. The range must not collapse to a point."""
    for n in ("bonds", "trades"):
        (tmp_path / f"{n}.csv").write_text((folder / f"{n}.csv").read_text())
    c = pd.read_csv(folder / "curve.csv")
    c.loc[c.index >= len(c) - 20, "b0"] += 0.04
    c.to_csv(tmp_path / "curve.csv", index=False)
    out = engine.value_market(data_io.load_market(tmp_path))
    assert (out.spread_bp < 0).mean() > 0.5
    assert (out.price_high_90 - out.price_low_90 > 0.01).all()


@pytest.mark.parametrize("cost", [0.0, -1.0, float("nan"), float("inf")])
def test_impossible_costs_are_rejected(folder, cost):
    with pytest.raises(ValueError, match="costs must be positive"):
        engine.value_market(data_io.load_market(folder), c_over=cost)


def test_real_world_ratings_and_sectors_are_accepted(folder, valued, tmp_path):
    for n in ("trades", "curve"):
        (tmp_path / f"{n}.csv").write_text((folder / f"{n}.csv").read_text())
    b = pd.read_csv(folder / "bonds.csv")
    signs = np.resize(["+", "-", ""], len(b))
    b.assign(rating=b.rating.str.lower() + signs).to_csv(tmp_path / "bonds.csv", index=False)
    pd.testing.assert_frame_equal(engine.value_market(data_io.load_market(tmp_path)), valued)  # AA+ joins the AA group
    b.assign(sector=b.sector.replace("MFG", "PHARMA")).to_csv(tmp_path / "bonds.csv", index=False)
    assert (engine.value_market(data_io.load_market(tmp_path)).status == "OK").all()
    b.assign(rating=["BB+", *b.rating[1:]]).to_csv(tmp_path / "bonds.csv", index=False)
    with pytest.raises(ValueError, match="line 2: rating must be one of"):
        data_io.load_market(tmp_path)


def test_a_believable_but_wrong_last_price_is_flagged_and_nothing_else_is(folder, valued, tmp_path):
    for n in ("bonds", "curve"):
        (tmp_path / f"{n}.csv").write_text((folder / f"{n}.csv").read_text())
    t = pd.read_csv(folder / "trades.csv")
    last_day = pd.read_csv(folder / "curve.csv").date.max()
    i = t[t.date < last_day].groupby("bond_id").tail(1).iloc[-1].name  # the latest trade of a fresh bond
    t.loc[i, "clean_price"] *= 0.95
    t.to_csv(tmp_path / "trades.csv", index=False)
    out = engine.value_market(data_io.load_market(tmp_path))
    bond = str(t.bond_id[i])
    assert out.set_index("bond_id").warning[bond].startswith("CHECK_LAST_TRADE")
    assert (valued.warning != "").mean() < 0.03 and (out.warning != "").sum() <= (valued.warning != "").sum() + 1


@pytest.mark.parametrize("shock_day, alarm", [(None, False), (117, True), (60, False)])
def test_market_alarm_fires_in_a_crash_and_not_in_calm_or_long_after(tmp_path, shock_day, alarm):
    data_io.write_market(make_market(5, n_bonds=150, n_days=120, shock_day=shock_day), tmp_path)
    out = engine.value_market(data_io.load_market(tmp_path))
    assert bool(engine.market_alert(out.attrs["recent_misses"])) == alarm
    assert ("Market alert" in page.render(out, 1.0, 5.0)) == alarm
    assert (out.evidence[out.status == "OK"] == "WEAK").all() == alarm  # no price is called well supported in a crisis


def test_market_alarm_stays_quiet_without_enough_trades(small_features):
    eng = engine.fit(small_features, 80, 1 / 6, seed=0)
    assert engine.recent_misses(small_features.iloc[:0], eng, 80) is None and engine.market_alert(None) == ""


def test_evidence_grade_hand_examples():
    nan = float("nan")
    cases = [(5, True, 20, "STRONG"), (30, False, 3, "STRONG"), (31, True, 20, "FAIR"), (120, True, 20, "FAIR"), (nan, True, 20, "FAIR"),
             (121, True, 20, "WEAK"), (nan, False, 20, "WEAK"), (5, True, 2, "WEAK")]
    days, issuer, others, want = zip(*cases)
    assert list(engine.evidence_grade(days, issuer, others)) == list(want)


def test_a_rating_that_stopped_trading_is_graded_weak_and_the_rest_is_not(folder, valued, tmp_path):
    for n in ("bonds", "curve"):
        (tmp_path / f"{n}.csv").write_text((folder / f"{n}.csv").read_text())
    b, t = pd.read_csv(folder / "bonds.csv"), pd.read_csv(folder / "trades.csv")
    quiet = set(b.bond_id[b.rating == "A"])
    last_week = t.date >= str(pd.Timestamp(valued.valuation_date.iloc[0]).date() - pd.Timedelta(days=5))
    t[~(last_week & t.bond_id.isin(quiet))].to_csv(tmp_path / "trades.csv", index=False)
    out = engine.value_market(data_io.load_market(tmp_path))
    is_a = (b.rating == "A").to_numpy()
    assert (out.evidence[is_a] == "WEAK").all() and (out.comparable_bonds[is_a] == 0).all()
    assert (out.evidence[~is_a] == valued.evidence[~is_a]).all()


def test_a_bond_is_not_its_own_comparable(folder):
    m = data_io.load_market(folder)
    traded = m.trades[m.trades.day >= m.n_days - 5].bond_id.unique()
    for i in range(len(m.bonds)):
        same = [j for j in traded if j != i and m.bonds.rating[j] == m.bonds.rating[i]]
        assert engine.count_comparables(m, m.n_days)[i] == len(same)


def _busiest_issuer(folder):
    """Trades before the valuation day, the last trades of the issuer with most bonds traded lately, the newest one, the last day."""
    b, t = pd.read_csv(folder / "bonds.csv").set_index("bond_id"), pd.read_csv(folder / "trades.csv")
    last_day = pd.read_csv(folder / "curve.csv").date.max()
    t = t[t.date < last_day]
    last = t.groupby("bond_id").tail(1)
    last = last[last.date >= str((pd.Timestamp(last_day) - pd.Timedelta(days=4)).date())]
    issuer = last.bond_id.map(b.issuer_id)
    family = last[issuer == issuer.value_counts().index[0]]
    assert len(family) >= 3
    return t, family, family.date.idxmax(), last_day


def _value_with(folder, tmp_path, trades):
    for n in ("bonds", "curve"):
        (tmp_path / f"{n}.csv").write_text((folder / f"{n}.csv").read_text())
    trades.to_csv(tmp_path / "trades.csv", index=False)
    return engine.value_market(data_io.load_market(tmp_path)).set_index("bond_id")


@pytest.mark.parametrize("whole_issuer, clue", [(False, "CHECK_LAST_TRADE_ISSUER_CALM"), (True, "CHECK_LAST_TRADE_ISSUER_MOVED")])
def test_warning_says_if_the_issuers_other_bonds_fell_too(folder, tmp_path, whole_issuer, clue):
    """The same 8% fall in one bond: a lone odd trade, or every bond of the issuer falling together."""
    t, family, newest, _ = _busiest_issuer(folder)
    t.loc[family.index if whole_issuer else [newest], "clean_price"] *= 0.92
    out = _value_with(folder, tmp_path, t)
    assert out.warning[str(t.bond_id[newest])] == clue


def test_a_doubtful_rise_cannot_raise_the_lending_value_until_another_trade_agrees(folder, tmp_path):
    t, _, newest, last_day = _busiest_issuer(folder)
    two_ago, one_ago = [str((pd.Timestamp(last_day) - pd.Timedelta(days=k)).date()) for k in (2, 1)]
    t = t[~((t.bond_id == t.bond_id[newest]) & (t.date >= two_ago) & (t.index != newest))]
    t.loc[newest, "date"] = two_ago
    bond, normal = str(t.bond_id[newest]), _value_with(folder, tmp_path, t)
    t.loc[newest, "clean_price"] *= 1.08
    odd = _value_with(folder, tmp_path, t)
    assert odd.lending_held[bond] and not normal.lending_held[bond] and odd.warning[bond].startswith("CHECK_LAST_TRADE")
    assert odd.price[bond] > 1.05 * normal.price[bond]  # the price still shows what the market last paid
    assert odd.lending_value[bond] == pytest.approx(normal.lending_value[bond], rel=0.01)
    twice = _value_with(folder, tmp_path, pd.concat([t, t.loc[[newest]]]))  # the same typo entered twice in a day confirms nothing
    assert twice.lending_held[bond]
    agreed = _value_with(folder, tmp_path, pd.concat([t, t.loc[[newest]].assign(date=one_ago)]))
    assert not agreed.lending_held[bond] and agreed.lending_value[bond] > 1.05 * normal.lending_value[bond]


def test_silent_bonds_are_warned_when_their_issuer_falls(folder, tmp_path):
    """Trouble at the issuer: its bonds that traded all fall 8%. One bond has no recent trade, so its own data shows nothing."""
    t, family, newest, _ = _busiest_issuer(folder)
    silent = family.bond_id[family.index != newest].iloc[0]
    t = t[~((t.bond_id == silent) & (t.date >= family.date.min()))]
    calm = _value_with(folder, tmp_path, t)
    t.loc[[i for i in family.index if i in t.index], "clean_price"] *= 0.92
    out = _value_with(folder, tmp_path, t)
    assert calm.warning[str(silent)] == "" and out.warning[str(silent)] == "ISSUER_FELL"
    assert set(out.index[out.warning == "ISSUER_FELL"]) <= set(pd.read_csv(folder / "bonds.csv", dtype=str).pipe(
        lambda b: b.bond_id[b.issuer_id == b.issuer_id[b.bond_id == str(silent)].iloc[0]]))


def _with_news(folder, tmp_path, event, days_ago):
    """Value the market with one event about the busiest issuer. Returns (values, its bond ids, their last trade dates, the event's date)."""
    t, family, _, last_day = _busiest_issuer(folder)
    b = pd.read_csv(folder / "bonds.csv")
    issuer = b.issuer_id[b.bond_id == family.bond_id.iloc[0]].iloc[0]
    when = str((pd.Timestamp(last_day) - pd.Timedelta(days=days_ago)).date())
    (tmp_path / "events.csv").write_text(f"issuer_id,date,event\n{issuer},{when},{event}\n")
    ids = b.bond_id[b.issuer_id == issuer]
    return _value_with(folder, tmp_path, t), ids.astype(str).tolist(), t.groupby("bond_id").date.max().reindex(ids).to_numpy(), when


@pytest.mark.parametrize("event", ["DOWNGRADE", "distress"])
def test_no_value_after_bad_news_until_the_bond_trades_again(folder, valued, tmp_path, event):
    out, ids, last, when = _with_news(folder, tmp_path, event, days_ago=2)
    traded_since = np.array([isinstance(d, str) and d > when for d in last])
    assert traded_since.any() and not traded_since.all()  # the test covers both kinds
    mine = out.loc[ids]
    assert (mine.status[traded_since] == "OK").all() and (mine.status[~traded_since] == "NEWS_SINCE_LAST_TRADE").all()
    assert mine.loc[~traded_since, ["price", "price_low_90", "price_high_90", "lending_value", "haircut_pct"]].isna().all().all()
    others = [i for i in out.index if i not in ids]
    pd.testing.assert_frame_equal(out.loc[others], valued.set_index("bond_id").loc[others])


def test_after_a_default_no_bond_of_the_issuer_is_valued_even_if_it_trades(folder, tmp_path):
    out, ids, *_ = _with_news(folder, tmp_path, "DEFAULT", days_ago=30)
    assert (out.status[ids] == "ISSUER_DEFAULT").all() and out.loc[ids, ["price", "lending_value"]].isna().all().all()
    assert "seniority" in page.render(out.reset_index(), 1.0, 5.0)


def test_news_after_the_valuation_date_is_not_used(folder, valued, tmp_path):
    out, *_ = _with_news(folder, tmp_path, "DEFAULT", days_ago=-1)
    pd.testing.assert_frame_equal(out.reset_index(), valued)


@pytest.mark.parametrize("row, message", [("NOBODY,2024-03-01,DEFAULT", "events.csv line 2: issuer_id is not in bonds.csv"),
                                          ("0,2024-03-01,RUMOUR", "events.csv line 2: event must be one of"), ("0,01/03/2024,DEFAULT", "events.csv line 2: bad date")])
def test_a_bad_events_file_stops_the_run(folder, tmp_path, row, message):
    (tmp_path / "events.csv").write_text(f"issuer_id,date,event\n{row}\n")
    with pytest.raises(ValueError, match=message):
        _value_with(folder, tmp_path, pd.read_csv(folder / "trades.csv"))


@pytest.mark.parametrize("keep_last_week, alert", [(1.0, False), (0.1, True), (0.0, True)])
def test_a_broken_trade_feed_is_not_reported_as_a_calm_market(folder, tmp_path, keep_last_week, alert):
    t = pd.read_csv(folder / "trades.csv")
    end = pd.Timestamp(pd.read_csv(folder / "curve.csv").date.max())
    recent = (end - pd.to_datetime(t.date)).dt.days <= 7
    out = _value_with(folder, tmp_path, t[~recent | (np.random.default_rng(0).random(len(t)) < keep_last_week)])
    assert bool(out.attrs["feed_alert"]) == alert
    assert (out.evidence[out.status == "OK"] == "WEAK").all() == alert
    assert ("Trade data alert" in page.render(out.reset_index(), 1.0, 5.0)) == alert


# ---- cases found by an independent review of the features above
def test_one_odd_trade_cannot_move_a_whole_quiet_rating_group(folder, tmp_path):
    b = pd.read_csv(folder / "bonds.csv").set_index("bond_id")
    t, _, newest, last_day = _busiest_issuer(folder)
    group = b.index[b.rating == b.rating[t.bond_id[newest]]]
    t = t[~(t.bond_id.isin(group) & (t.date >= str((pd.Timestamp(last_day) - pd.Timedelta(days=12)).date())) & (t.index != newest))]
    calm = _value_with(folder, tmp_path, t)
    t.loc[newest, "clean_price"] *= 1.08
    odd = _value_with(folder, tmp_path, t)
    ids = [str(i) for i in group]
    assert (calm.status[ids] == "OK").all() and (odd.status[ids] == "RATING_LEVEL_UNRELIABLE").all() and odd.price[ids].isna().all()
    assert (odd.status.drop(ids) == "OK").all()


def test_a_held_lending_value_is_never_above_the_one_without_the_odd_trade(folder, tmp_path):
    """An odd rise long ago, then silence: the bond must not be treated as fresh because of a trade we doubt."""
    t, _, newest, last_day = _busiest_issuer(folder)
    bond = t.bond_id[newest]
    old = str((pd.Timestamp(last_day) - pd.Timedelta(days=20)).date())
    t = t[~((t.bond_id == bond) & (t.date >= old))]
    silent = _value_with(folder, tmp_path, t)
    row = t[t.bond_id == bond].tail(1)
    odd = _value_with(folder, tmp_path, pd.concat([t, row.assign(date=old, clean_price=row.clean_price * 1.08)]))
    assert odd.lending_held[str(bond)] and odd.lending_value[str(bond)] <= silent.lending_value[str(bond)] + 0.02


def test_never_traded_bond_is_protected_from_its_issuers_odd_rise_and_weak_if_they_are_all_stale(folder, tmp_path):
    t, family, newest, last_day = _busiest_issuer(folder)
    never = family.bond_id[family.index != newest].iloc[0]
    t = t[t.bond_id != never]
    calm = _value_with(folder, tmp_path, t)
    t.loc[newest, "clean_price"] *= 1.08
    odd = _value_with(folder, tmp_path, t)
    assert calm.evidence[str(never)] == "FAIR" and odd.warning[str(never)] == "ISSUER_ROSE" and odd.lending_held[str(never)]
    assert odd.lending_value[str(never)] == pytest.approx(calm.lending_value[str(never)], abs=0.5)
    m = data_io.load_market(folder)
    i = m.bonds.index[m.bonds.external_id == str(never)][0]
    mates = m.bonds.issuer_id == m.bonds.issuer_id[i]
    m.n_days = int(m.trades.day[m.trades.bond_id.isin(m.bonds.index[mates])].max()) + engine.STALE_DAYS + 1
    assert not engine.has_fresh_siblings(m)[i]


def test_corrupting_future_trades_changes_no_earlier_range(small_market):
    """The whole path, daily adjustment included, not only the features."""
    m, cut, got = small_market, 74, []
    for factor in (1.0, 3.0):
        t = m.trades.copy()
        t.loc[t.day >= cut, "observed_spread"] *= factor
        f = features.build_features(m.bonds, t, m.n_days)
        eng = engine.fit(f, m.n_days, 1 / 6, seed=0)
        x = f[f.anchor.notna() & (f.day < cut) & (f.day >= engine.split_days(m.n_days)["t2"])]
        p = eng.predict(x)
        got.append(np.column_stack([*eng.intervals(p, x)[0.1], eng.lending_spread(p, x)]))
    assert len(got[0]) > 20 and np.array_equal(*got)


def test_a_small_odd_trade_is_named_in_the_warning_and_sizes_never_change_a_number(folder, tmp_path):
    t, _, newest, _ = _busiest_issuer(folder)
    t.loc[newest, "clean_price"] *= 0.92
    t = t[~((t.bond_id == t.bond_id[newest]) & (t.date == t.date[newest]) & (t.index != newest))]
    bond, plain = str(t.bond_id[newest]), _value_with(folder, tmp_path, t)
    usual = _value_with(folder, tmp_path, t.assign(size_cr=10.0))
    small = _value_with(folder, tmp_path, t.assign(size_cr=np.where(t.index == newest, 1.0, 10.0)))
    blank = _value_with(folder, tmp_path, t.assign(size_cr=""))
    assert small.warning[bond] == plain.warning[bond] + "_SMALL_SIZE" and usual.warning[bond] == blank.warning[bond] == plain.warning[bond]
    pd.testing.assert_frame_equal(small.drop(columns="warning"), plain.drop(columns="warning"))
    with pytest.raises(ValueError, match="trades.csv line 2: bad size_cr"):
        _value_with(folder, tmp_path, t.assign(size_cr="big"))


def test_repeated_odd_prints_in_one_bond_cannot_lift_the_lending_value_of_its_rating_group(folder, tmp_path):
    """4 bonds trade, so the group level is usable, but 4 prints of one odd price outvote the other 3 bonds in its median."""
    b = pd.read_csv(folder / "bonds.csv").set_index("bond_id")
    t, _, _, last_day = _busiest_issuer(folder)
    end = pd.Timestamp(last_day)
    back, rating = (end - pd.to_datetime(t.date)).dt.days, t.bond_id.map(b.rating)
    r = rating[back <= 5].value_counts().index[0]
    few = t[(rating == r) & (back <= 5)].drop_duplicates("bond_id").head(4)
    t = t[~((rating == r) & (back <= 5)) | t.index.isin(few.index)]
    row = t.loc[[few.index[-1]]].assign(date=str((end - pd.Timedelta(days=1)).date()))
    calm = _value_with(folder, tmp_path, pd.concat([t, row]))
    odd = _value_with(folder, tmp_path, pd.concat([t, *[row.assign(clean_price=row.clean_price * 1.08)] * 4]))
    both = (calm.status == "OK") & (odd.status == "OK")
    rose = both & (odd.price > calm.price + 1)
    rose[str(row.bond_id.iloc[0])] = False
    assert rose.sum() >= 5  # the scene works: other bonds' prices did move
    assert (odd.lending_value - calm.lending_value)[both].max() < 1
    assert odd.lending_held[rose].all() and (odd.warning[rose] != "").all()


def test_small_size_needs_a_size_on_the_last_day_and_sizes_must_be_positive(folder, tmp_path):
    t = pd.DataFrame({"bond_id": [1, 1, 1, 2, 2], "day": [1, 2, 3, 1, 2], "size_cr": [10.0, 1.0, np.nan, 10.0, 1.0]})
    assert engine._small_last_day(t) == {2}
    with pytest.raises(ValueError, match="trades.csv line 2: size_cr must be positive"):
        _value_with(folder, tmp_path, pd.read_csv(folder / "trades.csv").assign(size_cr=-5))


def test_absurd_cost_ratio_is_a_clear_error(folder):
    with pytest.raises(ValueError, match="cost ratio must be between"):
        engine.value_market(data_io.load_market(folder), c_over=1e8)


def test_trades_after_a_default_do_not_move_other_bonds(folder, tmp_path):
    t, family, newest, last_day = _busiest_issuer(folder)
    b = pd.read_csv(folder / "bonds.csv")
    issuer = b.issuer_id[b.bond_id == t.bond_id[newest]].iloc[0]
    when = str((pd.Timestamp(last_day) - pd.Timedelta(days=6)).date())
    (tmp_path / "events.csv").write_text(f"issuer_id,date,event\n{issuer},{when},DEFAULT\n")
    mine = t.bond_id.isin(b.bond_id[b.issuer_id == issuer]) & (t.date >= when)
    pd.testing.assert_frame_equal(_value_with(folder, tmp_path, t.assign(clean_price=t.clean_price * np.where(mine, 0.9, 1.0))), _value_with(folder, tmp_path, t))


@pytest.mark.parametrize("stuck_days, alert", [(0, False), (4, False), (5, True), (12, True)])
def test_a_stuck_government_curve_is_reported(folder, tmp_path, stuck_days, alert):
    c = pd.read_csv(folder / "curve.csv")
    k = ["b0", "b1", "b2", "tau"]
    if stuck_days:
        c.loc[c.index[-stuck_days:], k] = c.loc[c.index[-stuck_days - 1], k].to_numpy()
    (tmp_path / "bonds.csv").write_text((folder / "bonds.csv").read_text())
    (tmp_path / "trades.csv").write_text((folder / "trades.csv").read_text())
    c.to_csv(tmp_path / "curve.csv", index=False)
    out = engine.value_market(data_io.load_market(tmp_path))
    assert ("Government curve alert" in page.render(out, 1.0, 5.0)) == alert == (out.evidence == "WEAK").all()


def test_a_last_price_with_accrued_interest_included_is_named_and_not_lent_on(folder, tmp_path):
    t = pd.read_csv(folder / "trades.csv")
    last_day = pd.read_csv(folder / "curve.csv").date.max()
    t, m = t[t.date < last_day], data_io.load_market(folder)
    last = t.groupby("bond_id").tail(1)
    accrued = pd.Series([pricing.accrued(m.bond_objs[b], pd.Timestamp(d).date()) for b, d in zip(last.bond_id, last.date)], last.index)
    recent = last.date >= str((pd.Timestamp(last_day) - pd.Timedelta(days=5)).date())
    i = accrued[recent & (accrued > 2)].index[0]
    bond, clean = str(t.bond_id[i]), _value_with(folder, tmp_path, t)
    t.loc[i, "clean_price"] += accrued[i]
    out = _value_with(folder, tmp_path, t)
    assert clean.warning[bond] == "" and out.warning[bond] == "CHECK_LAST_TRADE_LOOKS_DIRTY" and out.lending_held[bond]
    assert out.lending_value[bond] == pytest.approx(clean.lending_value[bond], abs=1)
