"""Synthetic Indian-corporate-bond market with a hidden true spread and sparse, noisy trades.

Everything is drawn from ONE np.random.default_rng(seed), so a seed fully determines the market."""
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from illiquid import curve as curve_mod
from illiquid import pricing

RATINGS = ("AAA", "AA", "A", "BBB")
SECTORS = ("FIN", "NBFC", "INFRA", "PSU", "MFG")
TIERS = ("liquid", "medium", "illiquid")
BASE_DATE = date(2024, 1, 1)

BASE_SPREAD = np.array([0.0060, 0.0110, 0.0180, 0.0300])  # by rating
SECTOR_EFFECT = {"FIN": 0.0, "NBFC": 0.0020, "INFRA": 0.0010, "PSU": -0.0010, "MFG": 0.0005}
TENOR_SLOPE = 0.0004  # extra spread per year to maturity
ISSUER_SD = 0.0020  # issuer random effect
TIER_PREMIUM = np.array([0.0, 0.0015, 0.0040])  # illiquidity premium
TIER_PROBS = {"AAA": [.40, .35, .25], "AA": [.40, .35, .25], "A": [.20, .40, .40], "BBB": [.10, .30, .60]}
TIER_SIZE_MEDIAN_CR = np.array([1000.0, 400.0, 100.0])  # issue size
TRADE_RATE = np.array([0.6, 0.1, 0.015])  # Poisson trades per bond per day
TRADE_SIZE_MEDIAN_CR = np.array([10.0, 4.0, 1.5])
PRICE_NOISE_SD = np.array([0.03, 0.08, 0.20])  # price points, before the small-size multiplier
FACTOR_SD = np.array([0.00010, 0.00015, 0.00020, 0.00030])  # daily sd of the per-rating common factor
SHOCK_JUMP = np.array([0.0010, 0.0020, 0.0040, 0.0080])  # bigger for lower ratings
SHOCK_VOL_MULT = 2.5  # factor volatility after the shock


def rating_code(rating: str) -> int:
    if rating not in RATINGS:
        raise ValueError(f"unknown rating {rating!r}; expected one of {RATINGS}")
    return RATINGS.index(rating)


@dataclass
class Market:
    bonds: pd.DataFrame
    curve: pd.DataFrame
    truth: pd.DataFrame  # (day, bond_id, true_spread), sorted day-major
    trades: pd.DataFrame  # (day, bond_id, clean_price, size_cr, observed_spread)
    n_days: int
    shock_day: int | None
    bond_objs: list
    base_date: date = BASE_DATE
    events: pd.DataFrame | None = None  # bad news the lender told us: (issuer_id, day, event)

    def date(self, day: int) -> date:
        return self.base_date + timedelta(days=int(day))

    def curve_params(self, day: int) -> tuple:
        r = self.curve.iloc[int(day)]
        return (r.b0, r.b1, r.b2, r.tau)

    def curve_rows(self, days) -> np.ndarray:
        return self.curve[["b0", "b1", "b2", "tau"]].to_numpy()[np.asarray(days)]

    def true_spread(self, day, bond_id) -> np.ndarray:
        grid = self.truth["true_spread"].to_numpy().reshape(self.n_days, len(self.bonds))
        return grid[np.asarray(day), np.asarray(bond_id)]


def make_market(seed: int, n_bonds: int = 400, n_days: int = 250, shock_day: int | None = None) -> Market:
    rng = np.random.default_rng(seed)
    curve = curve_mod.make_curve(rng, n_days)

    # --- issuers carry rating, sector and a persistent random effect
    n_issuers = max(n_bonds // 3, 4)
    iss_rating = rng.choice(len(RATINGS), size=n_issuers, p=[.15, .25, .35, .25])
    iss_sector = rng.choice(len(SECTORS), size=n_issuers)
    iss_effect = rng.normal(0, ISSUER_SD, size=n_issuers)

    # --- bonds
    issuer = rng.integers(0, n_issuers, size=n_bonds)
    rating = iss_rating[issuer]
    tier = np.array([rng.choice(3, p=TIER_PROBS[RATINGS[r]]) for r in rating])
    tenor0 = rng.uniform(n_days / 365 + 0.3, 10.0, size=n_bonds)  # alive for the whole sample
    maturity = [BASE_DATE + timedelta(days=int(t * 365)) for t in tenor0]
    issue = [BASE_DATE - timedelta(days=int(d)) for d in rng.uniform(100, 1500, size=n_bonds)]
    coupon = np.round((0.072 + BASE_SPREAD[rating]) / 0.0025) * 0.0025
    bonds = pd.DataFrame({
        "bond_id": np.arange(n_bonds),
        "issuer_id": issuer,
        "rating": [RATINGS[r] for r in rating],
        "sector": [SECTORS[iss_sector[i]] for i in issuer],
        "coupon": coupon,
        "frequency": rng.choice([1, 2, 4], size=n_bonds, p=[.3, .5, .2]),
        "issue_date": issue,
        "maturity_date": maturity,
        "issue_size_cr": TIER_SIZE_MEDIAN_CR[tier] * rng.lognormal(0, 0.5, size=n_bonds),
        "liquidity_tier": [TIERS[t] for t in tier],
    })
    bond_objs = [
        pricing.Bond(r.coupon, int(r.frequency), r.issue_date, r.maturity_date) for r in bonds.itertuples()
    ]

    # --- per-rating common factor: random walk, optional jump + higher vol after the shock
    sd = np.tile(FACTOR_SD[:, None], (1, n_days))
    steps = rng.normal(size=(len(RATINGS), n_days))
    if shock_day is not None:
        sd[:, shock_day:] *= SHOCK_VOL_MULT
    steps = steps * sd
    steps[:, 0] = 0.0
    if shock_day is not None:
        steps[:, shock_day] += SHOCK_JUMP
    factor = np.cumsum(steps, axis=1)

    # --- true spread matrix [day, bond]
    days = np.arange(n_days)
    tenor = tenor0[None, :] - days[:, None] / 365.0
    static = (BASE_SPREAD[rating] + np.array([SECTOR_EFFECT[SECTORS[iss_sector[i]]] for i in issuer])
              + iss_effect[issuer] + TIER_PREMIUM[tier])
    true = np.maximum(static[None, :] + TENOR_SLOPE * tenor + factor[rating].T, 0.0005)
    truth = pd.DataFrame({
        "day": np.repeat(days, n_bonds),
        "bond_id": np.tile(np.arange(n_bonds), n_days),
        "true_spread": true.ravel(),
    })

    # --- trades: Poisson counts by tier; price = true clean price + noise (bigger if small / illiquid)
    counts = rng.poisson(TRADE_RATE[tier][None, :], size=(n_days, n_bonds))
    t_day, t_bond = np.nonzero(counts)
    reps = counts[t_day, t_bond]
    t_day, t_bond = np.repeat(t_day, reps), np.repeat(t_bond, reps)
    size = np.clip(TRADE_SIZE_MEDIAN_CR[tier[t_bond]] * rng.lognormal(0, 1.0, size=len(t_day)), 0.1, 200)
    noise = rng.normal(size=len(t_day)) * PRICE_NOISE_SD[tier[t_bond]] * (1 + 3 / (1 + size))
    price, obs_spread = np.empty(len(t_day)), np.empty(len(t_day))
    curve_arr = curve[["b0", "b1", "b2", "tau"]].to_numpy()
    for i, (d, b) in enumerate(zip(t_day, t_bond)):
        dt = BASE_DATE + timedelta(days=int(d))
        params = curve_arr[d]
        price[i] = pricing.clean_price(bond_objs[b], dt, params, true[d, b]) + noise[i]
        obs_spread[i] = pricing.spread_from_clean_price(bond_objs[b], dt, params, price[i])
    trades = pd.DataFrame({"day": t_day, "bond_id": t_bond, "clean_price": price,
                           "size_cr": size, "observed_spread": obs_spread})
    return Market(bonds, curve, truth, trades, n_days, shock_day, bond_objs)
