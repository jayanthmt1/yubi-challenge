"""The unchanged engine on Indian corporate bonds, from monthly files you download by hand from BSE.

  PYTHONPATH=src uv run --frozen python scripts/bse_monthly.py FOLDER     Indian test
  PYTHONPATH=src uv run --frozen python scripts/bse_monthly.py --us 2021  rehearsal: shipped US trades, squeezed to the same shape

Get the files: BSE > Markets > Debt > Historical Data > "Corporate Bond - OTC Trades", one calendar month at a time, 12 in a row
(we used December 2025 to November 2026). BSE's terms bar automated collection and we may not republish its files, so none are here.

BSE gives one row per bond per month, with the month's average yield, dated on the bond's last trade. The first 3 months only choose
the bonds and their risk groups. The last fifth of the remaining days is the test. We forecast yield, so no government curve is needed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from illiquid import features, real_data
from illiquid.simulate import RATINGS

MONTHS, FORMATION = 12, 3


def read_bse(folder) -> pd.DataFrame:
    names = ["date", "code", "isin", "issuer", "coupon", "maturity", "last_price", "price", "yield_pct", "turnover", "trades"]
    parts = []
    for path in sorted(Path(folder).glob("*.csv")):
        d = pd.read_csv(path, dtype=str, header=0, names=names, usecols=range(11), index_col=False)
        d = d[d["isin"].fillna("").str.match(r"^IN[A-Z0-9]{10}$")].copy()
        for c in ("coupon", "yield_pct", "turnover"):
            d[c] = pd.to_numeric(d[c].str.replace(",", ""), errors="coerce")
        d["date"] = pd.to_datetime(d.date, format="%d %b %Y")
        d["maturity"] = pd.to_datetime(d.maturity, format="%d/%m/%Y", errors="coerce")
        d["month"] = d.date.dt.to_period("M")
        if d.month.nunique() != 1:
            print(f"left out, not a single month: {path.name}")
            continue
        parts.append(d)
    if not parts:
        raise SystemExit(f"no monthly BSE files in {folder}")
    r = pd.concat(parts)
    return r[(r.yield_pct > 0) & r.maturity.notna()].drop_duplicates(["isin", "month"])


def squeeze_us(year: str) -> pd.DataFrame:
    b = pd.read_csv(f"data/real/{year}_bonds.csv", parse_dates=["maturity_date"])
    t = pd.read_csv(f"data/real/{year}_trades.csv.gz")
    t["date"] = pd.Timestamp(b.window_start[0]) + pd.to_timedelta(t.day, unit="D")
    t["month"] = t.date.dt.to_period("M")
    g = t.groupby(["bond_id", "month"]).agg(date=("date", "max"), yield_pct=("spread_bp", "mean"), turnover=("day", "size")).reset_index()
    g = g.merge(b[["bond_id", "issuer_id", "maturity_date"]], on="bond_id").assign(coupon=0.0)
    g["yield_pct"] /= 100
    return g.rename(columns={"bond_id": "isin", "issuer_id": "issuer", "maturity_date": "maturity"})


def build(r: pd.DataFrame):
    """Rows -> (bonds, trades, first day, number of days) in the engine's format."""
    months = sorted(r.month.unique())
    if len(months) != MONTHS or (months[-1] - months[0]).n != MONTHS - 1:
        raise SystemExit(f"need {MONTHS} months in a row, got {[str(m) for m in months]}")
    r = r.sort_values(["date", "isin"], kind="stable")  # so the result never depends on file names
    start = months[FORMATION].start_time
    n_days = (months[-1].end_time.normalize() - start).days + 1
    f = r[r.date < start].groupby("isin").agg(level=("yield_pct", "median"), months=("month", "nunique"), turnover=("turnover", "sum"),
                                              issuer=("issuer", "first"), coupon=("coupon", "last"), maturity=("maturity", "last")).reset_index()
    bonds = pd.DataFrame({
        "bond_id": np.arange(len(f)), "issuer_id": pd.factorize(f.issuer)[0], "sector": "NBFC",  # sector is not in the file
        "rating": [RATINGS[i] for i in np.searchsorted(f.level.quantile([.25, .5, .75]).to_numpy(), f.level)],  # earlier yield level
        "coupon": f.coupon / 100, "issue_size_cr": f.turnover.clip(lower=0.01), "maturity_date": f.maturity,
        "liquidity_tier": f.months.map({3: "liquid", 2: "medium", 1: "illiquid"})})
    t = r[r.date >= start].copy()
    t["bond_id"] = t["isin"].map(dict(zip(f["isin"], bonds.bond_id)))
    t = t.dropna(subset=["bond_id"]).reset_index(drop=True)
    t["bond_id"], t["day"] = t.bond_id.astype(int), (t.date - start).dt.days
    t["observed_spread"], t["clean_price"] = t.yield_pct / 100, np.nan
    years = ((t.maturity - t.date).dt.days / 365).clip(lower=0.05)
    prev = t.groupby("bond_id").observed_spread.shift().fillna(t.observed_spread).clip(lower=0.001)
    t["duration"] = (1 - (1 + prev) ** -years) / prev  # from the bond's previous yield
    return bonds, t, start.date(), n_days


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    rows = squeeze_us(sys.argv[2]) if sys.argv[1] == "--us" else read_bse(sys.argv[1])
    bonds, trades, start, n_days = build(rows)
    x = real_data.test_rows(bonds, trades, start, 1.0, 5.0, n_days)
    groups = {"all": x, **{g: x[x.silence == g] for g in features.SILENCE if (x.silence == g).sum() >= 30}}
    print(f"{len(bonds)} bonds, {len(trades)} bond-months from {start}, test = last fifth")
    print(pd.DataFrame({g: real_data.score(d, 1.0, 5.0) for g, d in groups.items()}).round(3).to_string())
