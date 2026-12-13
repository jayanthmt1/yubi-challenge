"""Read and write a market as three CSV files, so the engine can price data it has never seen.

bonds.csv : bond_id, issuer_id, rating, sector, coupon, frequency, issue_date, maturity_date, issue_size_cr, liquidity_tier
trades.csv: date, bond_id, clean_price   (per 100 face; optional size_cr = trade size, blank if unknown; other columns are ignored)
curve.csv : date, b0, b1, b2, tau        (Nelson-Siegel, continuous compounding; the LAST date is the valuation date)
events.csv: issuer_id, date, event       (optional: bad news about an issuer, one of EVENTS)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from illiquid import pricing
from illiquid.simulate import RATINGS, TIERS, Market

COLUMNS = {
    "bonds": ["bond_id", "issuer_id", "rating", "sector", "coupon", "frequency", "issue_date", "maturity_date",
              "issue_size_cr", "liquidity_tier"],
    "trades": ["date", "bond_id", "clean_price"],
    "curve": ["date", "b0", "b1", "b2", "tau"],
    "events": ["issuer_id", "date", "event"],
}
EVENTS = ("DOWNGRADE", "DISTRESS", "DEFAULT")
NUMERIC = {"coupon", "frequency", "issue_size_cr", "clean_price", "b0", "b1", "b2", "tau", "size_cr"}
OPTIONAL = {"size_cr"}  # may be missing or blank


def _read(folder: Path, name: str) -> pd.DataFrame:
    """Load one file as strings, then convert; any bad cell stops the run and names its line."""
    path = folder / f"{name}.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in COLUMNS[name] if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    if df.empty and name != "events":  # no news is fine
        raise ValueError(f"{path.name}: no rows")
    df = df[COLUMNS[name] + [c for c in df.columns if name == "trades" and c in OPTIONAL]].copy()
    for c in df.columns:
        if c in NUMERIC:
            conv = pd.to_numeric(df[c], errors="coerce").astype(float)
            bad = ~np.isfinite(conv) & ~((c in OPTIONAL) & (df[c].str.strip() == ""))
        elif c.endswith("date"):
            conv = pd.to_datetime(df[c], format="%Y-%m-%d", errors="coerce")
            bad = conv.isna()
        else:
            conv, bad = df[c].str.strip(), df[c].str.strip() == ""
        _reject(path.name, bad, f"bad {c}", df[c])
        df[c] = conv
    return df


def _reject(file: str, bad, why: str, values) -> None:
    bad = np.asarray(bad)
    if bad.any():
        i = int(np.argmax(bad))
        raise ValueError(f"{file} line {i + 2}: {why}: {str(values.iloc[i])!r}")  # +2: header and 1-based lines


def load_market(folder) -> Market:
    folder = Path(folder)
    b, t, c = (_read(folder, n) for n in ("bonds", "trades", "curve"))
    _reject("bonds.csv", b.bond_id.duplicated(), "duplicate bond_id", b.bond_id)
    # shortcut: AA+ and AA- share AA's peer group, split them once each has enough trades of its own
    rating = b.rating.str.upper().str.replace(r"[+-]$", "", regex=True)
    _reject("bonds.csv", ~rating.isin(RATINGS), f"rating must be one of {RATINGS}, with or without + or -", b.rating)
    b["rating"] = rating
    _reject("bonds.csv", ~b.liquidity_tier.isin(TIERS), f"liquidity_tier must be one of {TIERS}", b.liquidity_tier)
    _reject("bonds.csv", b.coupon > 1, "coupon must be a fraction (0.085 means 8.5%)", b.coupon)
    _reject("bonds.csv", b.issue_size_cr <= 0, "issue_size_cr must be positive", b.issue_size_cr)
    _reject("curve.csv", c.date.duplicated(), "duplicate date", c.date)
    _reject("curve.csv", c.tau <= 0, "tau must be positive", c.tau)

    # one curve row per calendar day; weekends and holidays carry the last published curve
    c = c.sort_values("date").set_index("date").asfreq("D").ffill()
    start, last = c.index[0], c.index[-1]
    n_days = (last - start).days  # trades on days 0..n_days-1 are usable; day n_days is the valuation day
    c = c.reset_index(drop=True)
    c.insert(0, "day", np.arange(len(c)))

    objs = []
    for i, r in enumerate(b.itertuples()):
        try:
            if r.frequency != int(r.frequency):
                raise ValueError(f"frequency must be whole, got {r.frequency}")
            objs.append(pricing.Bond(r.coupon, int(r.frequency), r.issue_date.date(), r.maturity_date.date()))
        except ValueError as e:
            raise ValueError(f"bonds.csv line {i + 2}: {e}") from None
    index = {k: i for i, k in enumerate(b.bond_id)}
    if "size_cr" in t:
        _reject("trades.csv", t.size_cr <= 0, "size_cr must be positive, or blank if unknown", t.size_cr)
    bonds = b.assign(external_id=b.bond_id, bond_id=np.arange(len(b)), issuer_id=pd.factorize(b.issuer_id)[0])

    _reject("trades.csv", ~t.bond_id.isin(index), "bond_id is not in bonds.csv", t.bond_id)
    _reject("trades.csv", (t.date < start) | (t.date > last), "date is outside curve.csv", t.date)
    m = Market(bonds, c, None, None, n_days, None, objs, start.date())
    t = t.assign(day=(t.date - start).dt.days, bond_id=t.bond_id.map(index))
    day = t.day.to_numpy()
    spreads = pricing.BatchPricer(objs).spreads(t.bond_id, start.toordinal() + day, m.curve_rows(day), t.clean_price)
    if np.isnan(spreads).any():
        i = int(np.argmax(np.isnan(spreads)))
        bond, when, price = objs[t.bond_id.iloc[i]], m.date(day[i]), t.clean_price.iloc[i]
        try:  # the one-row version knows what is wrong
            pricing.spread_from_clean_price(bond, when, m.curve_params(day[i]), price)
            raise ValueError(f"price {price} has no matching spread")
        except ValueError as e:
            raise ValueError(f"trades.csv line {i + 2}: {e}") from None
    # trees can split differently on a change in the 13th decimal, so drop digits far finer than any quote (0.0001 bp)
    t["observed_spread"] = spreads.round(8)
    t = t[t.day < n_days].sort_values("day", kind="stable").reset_index(drop=True)
    m.trades = t[["day", "bond_id", "clean_price", "observed_spread", *(OPTIONAL & set(t.columns))]]
    if (folder / "events.csv").exists():
        e = _read(folder, "events")
        e["event"] = e.event.str.upper()
        _reject("events.csv", ~e.event.isin(EVENTS), f"event must be one of {EVENTS}", e.event)
        _reject("events.csv", ~e.issuer_id.isin(b.issuer_id), "issuer_id is not in bonds.csv", e.issuer_id)
        e = e.assign(day=(e.date - start).dt.days, issuer_id=e.issuer_id.map(dict(zip(b.issuer_id, bonds.issuer_id))))
        m.events = e[e.day <= n_days]  # news after the valuation date was not known yet
        # trades since a default show expected recovery, not a credit spread, so they must not move the rest of the rating group
        since = m.events[m.events.event == "DEFAULT"].groupby("issuer_id").day.min()
        cutoff = bonds.issuer_id.map(since).fillna(np.inf).to_numpy()[m.trades.bond_id]
        m.trades = m.trades[m.trades.day < cutoff].reset_index(drop=True)
    return m


def write_market(m: Market, folder) -> None:
    """Save a simulated market in the input format. The hidden true spreads are left out on purpose."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    m.bonds[COLUMNS["bonds"]].to_csv(folder / "bonds.csv", index=False)
    dates = {d: m.date(d) for d in range(m.n_days)}
    m.trades.assign(date=m.trades.day.map(dates))[COLUMNS["trades"]].to_csv(folder / "trades.csv", index=False)
    m.curve.assign(date=m.curve.day.map(dates))[COLUMNS["curve"]].to_csv(folder / "curve.csv", index=False)
