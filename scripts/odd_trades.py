"""What happens after an odd trade? Real US trades shipped in data/real, test windows only. Nothing here is used to price.

  PYTHONPATH=src uv run --frozen python scripts/odd_trades.py

Odd = flagged by the engine's own rule (engine.unusual_last_trades) the day it trades. For each one we look at the bond's NEXT trade:
did the move stay or bounce back, and after a price rise, what would lending on the new or on the held value have cost?"""
from pathlib import Path

import numpy as np
import pandas as pd

from illiquid import decision, engine, features, real_data

FOLDER = Path("data/real")


def odd_trades(name: str) -> pd.DataFrame:
    bonds, trades, start = real_data.load(FOLDER, name)
    n = real_data.N_DAYS
    f = features.build_features(bonds, trades, n, base_date=start)
    eng = engine.fit(f, n, decision.critical_fractile(1.0, 5.0), seed=0)
    x = f[f.anchor.notna() & f.last_spread.notna() & (f.day >= engine.split_days(n)["t2"])].copy()
    p = eng.predict(x)
    lo, hi = eng.intervals(p, x)[engine.ALPHAS[engine.CONFIDENCE.index(0.95)]]
    x["mid"], x["lend"], x["duration"] = p[0.5], eng.lending_spread(p, x), trades.duration.to_numpy()[x.index]
    x["surprise"], x["odd"] = x.y - x.mid, np.maximum(lo - x.y, x.y - hi) > hi - lo
    usual = trades.groupby("bond_id").volume.transform(lambda v: v.shift().expanding().median())  # earlier days only
    x["size"] = np.where(trades.volume < engine.SMALL * usual, "small", "usual or large")[x.index]
    x["issuer"] = bonds.issuer_id.to_numpy()[x.bond_id]
    x = x.sort_values(["bond_id", "day"])
    for c in ("y", "mid", "lend", "index_level", "day"):
        x["next_" + c] = x.groupby("bond_id")[c].shift(-1)
    odd = x[x.odd & x.next_y.notna()].copy()
    ratio = []
    for q in odd.itertuples():
        near = x[(x.issuer == q.issuer) & (x.bond_id != q.bond_id) & x.day.between(q.day - features.INDEX_WINDOW, q.day)]
        ratio.append(near.groupby("bond_id").surprise.last().median() / q.surprise if len(near) else np.nan)
    ratio, drift = np.array(ratio), odd.next_index_level - odd.index_level
    odd["issuer_bonds"] = np.where(np.isnan(ratio), "none traded", np.where(ratio >= 0.25, "moved too", "calm"))
    odd["kept"] = (odd.next_y - drift - odd.mid) / odd.surprise  # 1 = the move stayed, 0 = it bounced back
    odd["err_follow"], odd["err_ignore"] = 1e4 * (odd.next_mid - odd.next_y).abs(), 1e4 * (odd.mid + drift - odd.next_y).abs()
    # held = what we would lend on the next trade's day had the odd trade never happened
    queries = odd[["next_day", "bond_id"]].rename(columns={"next_day": "day"}).astype(int)
    q = features.build_features(bonds, trades.drop(odd.index[odd.surprise < 0]), n, base_date=start, queries=queries)
    ok = q.anchor.notna()
    without = pd.Series(np.nan, q.index)
    without[ok] = eng.lending_spread(eng.predict(q[ok]), q[ok])
    odd["held"] = np.fmax(odd.next_lend, without.to_numpy())
    return odd.assign(period="COVID" if name.startswith("covid") else "2021-25")


def loss(d: pd.DataFrame, spread: str) -> float:
    return float(np.mean(decision.loss(-100 * d[spread] * d.duration, -100 * d.next_y * d.duration, 1.0, 5.0)))


if __name__ == "__main__":
    odd = pd.concat([odd_trades(p.name[: -len("_bonds.csv")]) for p in sorted(FOLDER.glob("*_bonds.csv"))])
    for period, d in odd.groupby("period"):
        print(f"\n{period}: {len(d)} odd trades, median error at the next trade {d.err_follow.median():.0f} bp following it, {d.err_ignore.median():.0f} bp ignoring it")
        for name, g in [("all", d), *d.groupby("issuer_bonds")]:
            print(f"  issuer's other bonds: {name:12} {len(g):4} trades, stayed {(g.kept >= 0.75).mean():.0%}, bounced back {(g.kept <= 0.25).mean():.0%}")
        for name, g in d.groupby("size"):
            print(f"  volume that day: {name:15} {len(g):4} trades, stayed {(g.kept >= 0.75).mean():.0%}, bounced back {(g.kept <= 0.25).mean():.0%}, "
                  f"median next error {g.err_follow.median():.0f} bp following it, {g.err_ignore.median():.0f} bp ignoring it")
        up = d[d.surprise < 0]
        print(f"  {len(up)} price rises: lending loss {loss(up, 'next_lend'):.1f} on the new value, {loss(up, 'held'):.1f} if held; "
              f"lent too much {(up.next_lend < up.next_y).mean():.0%} against {(up.held < up.next_y).mean():.0%}")
