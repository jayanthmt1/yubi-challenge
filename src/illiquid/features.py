"""Point-in-time features for a query (bond i, day d). Uses ONLY trades with day < d (no look-ahead).

Trick to keep it simple and leak-free: build "as of end of day t" matrices from trades, then a query
on day d reads column t = d - 1.

The model predicts only a correction to the anchor: the bond's own last spread, moved by as much as its rating
group has moved since. A bond that never traded starts from its issuer's other bonds, or else its rating group.
The anchor is known the day before, so quantiles of the correction + anchor = quantiles of the spread, and trees
(which cannot extrapolate) keep working when the whole market shifts."""
from datetime import timedelta

import numpy as np
import pandas as pd

from illiquid.simulate import BASE_DATE, RATINGS, SECTORS, TIERS, rating_code

INDEX_WINDOW = 5  # days in the trailing rating-index window
DAYS_CAP = 60  # days_since_last_trade is capped here
SILENCE = ("0-7 days", "8-30 days", "over 30 days")  # ranges are calibrated separately for each; never traded = last
FEATURES = ["rating", "sector", "tier", "tenor", "coupon", "log_size", "days_since_last",
            "never_traded", "last_basis", "peer_move", "issuer_basis", "index_level"]


def _ffill_last_day(raw: np.ndarray):
    """raw[b, t] holds a value on days with a trade, NaN otherwise.
    Returns (carried-forward values, day of the carried value or -1)."""
    n_days = raw.shape[1]
    last_day = np.maximum.accumulate(np.where(np.isnan(raw), -1, np.arange(n_days)[None, :]), axis=1)
    vals = np.take_along_axis(raw, np.maximum(last_day, 0), axis=1)
    return np.where(last_day >= 0, vals, np.nan), last_day


def _rating_index(trades: pd.DataFrame, rating_of_bond: np.ndarray, n_days: int) -> np.ndarray:
    """R[r, t] = median observed spread of rating r over trades in days (t-W, t], carried forward."""
    r_trade = rating_of_bond[trades.bond_id.to_numpy()]
    day, y = trades.day.to_numpy(), trades.observed_spread.to_numpy()
    out = np.full((len(RATINGS), n_days), np.nan)
    for t in range(n_days):
        in_window = (day > t - INDEX_WINDOW) & (day <= t)
        for r in range(len(RATINGS)):
            sel = y[in_window & (r_trade == r)]
            if len(sel):
                out[r, t] = np.median(sel)
    return pd.DataFrame(out.T).ffill().to_numpy().T


def build_features(bonds: pd.DataFrame, trades: pd.DataFrame, n_days: int, queries: pd.DataFrame | None = None,
                   base_date=BASE_DATE) -> pd.DataFrame:
    """One row per query (day, bond_id), day <= n_days. Default queries = the trades themselves, in order.
    Meta columns + FEATURES; y and clean_price are NaN for a query that is not a trade."""
    rows = trades if queries is None else queries.assign(observed_spread=np.nan, clean_price=np.nan)
    nb = len(bonds)
    rating = np.array([rating_code(r) for r in bonds.rating])  # raises on an unknown rating
    sector = np.array([SECTORS.index(s) if s in SECTORS else len(SECTORS) for s in bonds.sector])  # any other sector = "other"
    tier = np.array([TIERS.index(t) for t in bonds.liquidity_tier])
    issuer = bonds.issuer_id.to_numpy()
    R = _rating_index(trades, rating, n_days)

    # end-of-day last trade per (bond, day), then carried forward in time
    last = trades.groupby(["bond_id", "day"]).last()
    b_idx, d_idx = last.index.get_level_values(0).to_numpy(), last.index.get_level_values(1).to_numpy()
    raw_spread, raw_price = np.full((nb, n_days), np.nan), np.full((nb, n_days), np.nan)
    raw_spread[b_idx, d_idx] = last.observed_spread.to_numpy()
    raw_price[b_idx, d_idx] = last.clean_price.to_numpy()
    S, last_day = _ffill_last_day(raw_spread)
    P, _ = _ffill_last_day(raw_price)

    # basis of each bond's last trade to the rating index on that trade's day
    r_col = rating[:, None]
    basis = S - np.where(last_day >= 0, R[r_col, np.maximum(last_day, 0)], np.nan)

    # mean basis of the issuer's OTHER bonds (their latest known basis)
    has = ~np.isnan(basis)
    n_iss = issuer.max() + 1
    tot, cnt = np.zeros((n_iss, n_days)), np.zeros((n_iss, n_days))
    np.add.at(tot, issuer, np.where(has, basis, 0.0))
    np.add.at(cnt, issuer, has.astype(float))
    other_cnt = cnt[issuer] - has
    with np.errstate(invalid="ignore", divide="ignore"):
        issuer_basis = np.where(other_cnt > 0, (tot[issuer] - np.where(has, basis, 0.0)) / other_cnt, np.nan)

    # ---- gather per query at column t = day - 1
    b, d = rows.bond_id.to_numpy(), rows.day.to_numpy()
    t = d - 1
    ok = t >= 0
    tt = np.maximum(t, 0)
    ld = last_day[b, tt]
    traded = ok & (ld >= 0)
    r_of_trade = rating[b]
    index_level = np.where(ok, R[r_of_trade, tt], np.nan)
    index_at_last = np.where(traded, R[r_of_trade, np.maximum(ld, 0)], np.nan)

    mat = pd.to_datetime(bonds.maturity_date).sub(pd.Timestamp(base_date)).dt.days.to_numpy()
    out = pd.DataFrame({
        "day": d, "bond_id": b, "tier_name": bonds.liquidity_tier.to_numpy()[b],
        "y": rows.observed_spread.to_numpy(), "clean_price": rows.clean_price.to_numpy(),
        "silence": np.select([traded & (d - ld <= 7), traded & (d - ld <= 30)], SILENCE[:2], SILENCE[2]),
        "last_spread": np.where(traded, S[b, tt], np.nan),
        "last_price": np.where(traded, P[b, tt], np.nan),
        "rating": r_of_trade, "sector": sector[b], "tier": tier[b],
        "tenor": (mat[b] - d) / 365.0, "coupon": bonds.coupon.to_numpy()[b],
        "log_size": np.log(bonds.issue_size_cr.to_numpy()[b]),
        "raw_days_since_last": np.where(traded, d - ld, np.nan),
        "days_since_last": np.where(traded, np.minimum(d - ld, DAYS_CAP), DAYS_CAP),
        "never_traded": (~traded).astype(int),
        "last_basis": np.where(traded, basis[b, tt], np.nan),
        "peer_move": index_level - index_at_last,
        "issuer_basis": np.where(ok, issuer_basis[b, tt], np.nan),
        "index_level": index_level,
    })
    out["anchor"] = out.index_level + out.last_basis.fillna(out.issuer_basis).fillna(0.0)
    return out


def bucket_median_baseline(df: pd.DataFrame, window: int = 60) -> np.ndarray:
    """Matrix baseline: median observed spread of the same rating x tenor-bucket (<2y, 2-5y, 5y+)
    over trades in the trailing `window` days (strictly before the query day). Falls back to the rating index."""
    cell = df.rating.to_numpy() * 3 + np.digitize(df.tenor.to_numpy(), [2, 5])
    day, y = df.day.to_numpy(), df.y.to_numpy()
    out = df.index_level.to_numpy().copy()
    for d in np.unique(day):
        past = (day >= d - window) & (day < d)
        med = pd.Series(y[past]).groupby(cell[past]).median()
        now = np.nonzero(day == d)[0]
        got = pd.Series(cell[now]).map(med).to_numpy()
        out[now] = np.where(np.isnan(got), out[now], got)
    return out
