"""Backtest on REAL trades: US corporate bonds (OSBAP / TRACE), six separate years including the COVID crash.

There is no hidden true price here. The test is the one a lender faces: the day before a bond trades again, say what
its spread will be, then compare with what it really traded at. The source has no ratings or coupons, so bonds are
grouped by their spread level BEFORE the window, and errors are in spread; the lending loss uses each bond's duration."""
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from illiquid import conformal, decision, engine, features
from illiquid.simulate import RATINGS

N_DAYS = 365
ALL = "all"


def load(folder: Path, name: str):
    b = pd.read_csv(folder / f"{name}_bonds.csv", parse_dates=["maturity_date"])
    t = pd.read_csv(folder / f"{name}_trades.csv.gz")
    freq = b.share_of_days_traded
    bonds = pd.DataFrame({
        "bond_id": b.bond_id, "issuer_id": b.issuer_id, "rating": [RATINGS[g] for g in b.risk_group], "sector": b.industry,
        "coupon": 0.0, "issue_size_cr": b.issue_size, "maturity_date": b.maturity_date,
        "liquidity_tier": np.where(freq >= 0.4, "liquid", np.where(freq >= 0.1, "medium", "illiquid"))})
    trades = t.assign(observed_spread=t.spread_bp / 1e4, clean_price=np.nan)
    return bonds, trades, dt.date.fromisoformat(b.window_start[0])


def last_trade_with_haircut(f: pd.DataFrame, n_days: int, q_star: float) -> pd.Series:
    """The fair rival: no model, just the last spread plus the same calibrated, daily-adjusted caution as ours."""
    w = engine.split_days(n_days)
    held = f[f.last_spread.notna() & f.anchor.notna() & (f.day >= w["t1"])]
    miss, day, group = (held.y - held.last_spread).to_numpy(), held.day.to_numpy(), held.silence.to_numpy()
    cal = day < w["t2"]
    start = conformal.group_offsets(miss[cal], group[cal], q_star)
    path = conformal.track_offsets(miss, day, group, q_star, start, w["t2"], n_days)
    return held.last_spread + [path.get(g, path[conformal.POOLED])[d] for g, d in zip(group, day)]


def test_rows(bonds, trades, start, c_under: float, c_over: float, n_days: int = N_DAYS) -> pd.DataFrame:
    """One row per trade in the last fifth of the window: what we said the day before, and what happened (bp)."""
    f = features.build_features(bonds, trades, n_days, base_date=start)
    q_star = decision.critical_fractile(c_under, c_over)
    eng = engine.fit(f, n_days, q_star, seed=0)
    x = f[f.anchor.notna() & f.last_spread.notna() & (f.day >= engine.split_days(n_days)["t2"])]
    p = eng.predict(x)
    out = pd.DataFrame({"bond": x.bond_id, "silence": x.silence, "actual": x.y, "last_trade": x.last_spread,
                        "last_trade_moved_with_peers": x.last_basis + x.index_level, "model": p[0.5], "lend": eng.lending_spread(p, x)})
    out["last_trade_haircut"] = last_trade_with_haircut(f, n_days, q_star)
    out["lo"], out["hi"] = eng.intervals(p, x)[0.1]
    out["lo_frozen"], out["hi_frozen"] = eng.intervals(p, x, online=False)[0.1]
    spreads = [c for c in out.columns if c not in ("bond", "silence")]
    out[spreads] *= 1e4
    out["duration"] = trades.duration.to_numpy()[x.index]
    return out


def score(r: pd.DataFrame, c_under: float, c_over: float) -> dict:
    # a spread 1bp too LOW values the bond about duration/100 points per 100 face too HIGH
    loss = lambda s: float(np.mean(decision.loss(-r[s] * r.duration / 100, -r.actual * r.duration / 100, c_under, c_over)))
    err = lambda s: (r[s] - r.actual).abs()
    return {"trades": len(r), "bonds": int(r.bond.nunique()), "error_model": float(err("model").mean()),
            "error_last_trade": float(err("last_trade").mean()), "error_last_trade_peers": float(err("last_trade_moved_with_peers").mean()),
            "median_error_model": float(err("model").median()), "median_error_last_trade": float(err("last_trade").median()),
            "coverage": float(r.actual.between(r.lo, r.hi).mean()), "coverage_frozen": float(r.actual.between(r.lo_frozen, r.hi_frozen).mean()),
            "width": float((r.hi - r.lo).mean()), "loss_lend": loss("lend"), "loss_model": loss("model"), "loss_last_trade": loss("last_trade"),
            "loss_last_trade_haircut": loss("last_trade_haircut")}


def run(folder, c_under: float = 1.0, c_over: float = 5.0) -> dict:
    """{window: {silence group: scores}} plus 'average', the plain mean over windows."""
    folder = Path(folder)
    names = sorted(p.name[: -len("_bonds.csv")] for p in folder.glob("*_bonds.csv"))
    if not names:
        raise FileNotFoundError(f"no *_bonds.csv in {folder}")
    res = {}
    for n in names:
        r = test_rows(*load(folder, n), c_under, c_over)
        res[n] = {g: score(r if g == ALL else r[r.silence == g], c_under, c_over) for g in (*features.SILENCE, ALL)}
    res["average"] = {g: {k: float(np.mean([res[n][g][k] for n in names])) for k in res[names[0]][g]} for g in (*features.SILENCE, ALL)}
    return res


def render(res: dict) -> str:
    L = ["# Real trades: US corporate bonds (OSBAP, CC BY 4.0)\n\nErrors and widths in bp, loss per 100 face. Each forecast is made the day before the trade.\n"]
    for w, groups in res.items():
        L.append(f"\n## {'average of all windows, COVID included' if w == 'average' else w}\n\n| days silent | trades | bonds | error: model | last trade | last trade + peers | 90% covers | frozen | width | loss: lending value | last trade + same haircut | model | last trade |\n" + "|---" * 13 + "|\n")
        for g, s in groups.items():
            L.append(f"| {g} | {s['trades']:.0f} | {s['bonds']:.0f} | {s['error_model']:.1f} | {s['error_last_trade']:.1f} | {s['error_last_trade_peers']:.1f} | "
                     f"{s['coverage']:.1%} | {s['coverage_frozen']:.1%} | {s['width']:.0f} | {s['loss_lend']:.2f} | {s['loss_last_trade_haircut']:.2f} | {s['loss_model']:.2f} | {s['loss_last_trade']:.2f} |\n")
    return "".join(L)
