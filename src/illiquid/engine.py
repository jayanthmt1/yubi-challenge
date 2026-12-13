"""The valuation engine: fit once, then quote any (bond, day). The backtest and the CSV command both use this,
so the numbers in the report describe the same code that prices your bonds."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from illiquid import conformal, decision, features, model, pricing

CONFIDENCE = (0.5, 0.8, 0.9, 0.95)  # nominal coverage; miscoverage alpha = 1 - confidence
ALPHAS = tuple(round(1 - c, 10) for c in CONFIDENCE)
# Only turns an infinite range (too little data to promise anything) into a very wide finite one. It must sit far outside the
# -5%..60% accepted on input: a limit near real values would squeeze a range to zero width and look like certainty.
SPREAD_CLIP = (-0.20, 0.60)
TAU = "tau"  # key of the one-sided decision offset, next to the alphas
MIN_TRAIN, MIN_CAL = 200, 30
MIN_COMPARABLES, FRESH_DAYS, STALE_DAYS = 3, 30, 120  # see evidence_grade
ALARM_DAYS, ALARM_SHARE, ALARM_MIN_TRADES = 3, 0.25, 50  # 90% ranges should miss 10%; see market_alert


def split_days(n_days: int) -> dict:
    """Walk-forward windows by day (250 days -> warmup 20, train [20,150), cal [150,200), test [200,250))."""
    warm, t1, t2 = int(0.08 * n_days), int(0.6 * n_days), int(0.8 * n_days)
    return {"warmup": warm, "t1": t1, "t2": t2, "end": n_days}


def prices(m, bond_ids, days, spreads) -> np.ndarray:
    """Clean price for each (bond, day, spread) row; NaN spread -> NaN price."""
    days = np.asarray(days)
    return pricing.BatchPricer(m.bond_objs).clean_prices(bond_ids, m.base_date.toordinal() + days, m.curve_rows(days),
                                                         np.clip(spreads, *SPREAD_CLIP))


@dataclass
class Engine:
    models: dict
    tau: float  # spread quantile to lend at
    static: dict  # {key: {silence group: (offset, source)}}, frozen after the calibration window
    online: dict  # {key: {silence group: array by day}}, adjusted daily from past misses
    n_train: int
    n_cal: int

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Raw spread quantiles = model's correction quantiles + the anchor known the day before."""
        return model.predict_quantiles(self.models, rows[features.FEATURES]).add(rows.anchor.to_numpy(), axis=0)

    def _offset(self, key, rows, online: bool):
        groups = rows.silence.to_numpy()
        if not online:
            return conformal.offsets_for(groups, self.static[key])
        path = self.online[key]
        return np.array([path.get(t, path[conformal.POOLED])[d] for t, d in zip(groups, rows.day)])

    def intervals(self, p, rows, online: bool = True) -> dict:
        """{alpha: (lo, hi)} in spread space, nested, always containing the point estimate."""
        med = p[0.5].to_numpy()
        return conformal.nest_intervals({
            a: conformal.widen(p[a / 2].to_numpy(), med, p[1 - a / 2].to_numpy(), self._offset(a, rows, online))
            for a in ALPHAS})

    def lending_spread(self, p, rows, online: bool = True) -> np.ndarray:
        """The tau quantile of the spread, kept in order with the ranges. Each is adjusted separately, so without this
        a lending value could drift below the bottom of the 90% range. tau = 5/6 must lie between the upper ends of the
        50% range (the 75% point) and the 80% range (the 90% point)."""
        wanted = p[self.tau].to_numpy() + self._offset(TAU, rows, online)
        ends = {0.5: p[0.5].to_numpy()}
        for a, (lo, hi) in self.intervals(p, rows, online).items():
            ends[a / 2], ends[1 - a / 2] = lo, hi
        below, above = [q for q in ends if q <= self.tau], [q for q in ends if q >= self.tau]
        return np.clip(wanted, ends[max(below)] if below else None, ends[min(above)] if above else None)


def fit(f: pd.DataFrame, n_days: int, q_star: float, seed: int) -> Engine:
    """Train on the first window, calibrate on the second, then keep adjusting daily. Days only move forward."""
    w = split_days(n_days)
    f = f[f.anchor.notna() & f.y.notna() & (f.day >= w["warmup"])]
    train, held = f[f.day < w["t1"]], f[f.day >= w["t1"]]
    cal = (held.day < w["t2"]).to_numpy()
    if len(train) < MIN_TRAIN or cal.sum() < MIN_CAL:
        raise ValueError(f"not enough trades: {len(train)} to train (need {MIN_TRAIN}), {cal.sum()} to calibrate (need {MIN_CAL})")
    tau = 1 - q_star  # price falls as spread rises: the q* price quantile is the (1-q*) spread quantile
    levels = sorted({0.5, tau, *(a / 2 for a in ALPHAS), *(1 - a / 2 for a in ALPHAS)})
    models = model.fit_quantile_models(train[features.FEATURES], (train.y - train.anchor).to_numpy(), levels, seed)
    eng = Engine(models, tau, {}, {}, len(train), int(cal.sum()))

    p, y = eng.predict(held), held.y.to_numpy()
    scores = {a: conformal.cqr_scores(p[a / 2].to_numpy(), p[1 - a / 2].to_numpy(), y) for a in ALPHAS}
    scores[TAU] = y - p[tau].to_numpy()  # one-sided
    days, groups = held.day.to_numpy(), held.silence.to_numpy()
    for key, s in scores.items():
        alpha = q_star if key == TAU else key
        eng.static[key] = conformal.group_offsets(s[cal], groups[cal], alpha)
        eng.online[key] = conformal.track_offsets(s, days, groups, alpha, eng.static[key], w["t2"], n_days)
    if any(np.isinf(offset) for offset, _ in eng.static[TAU].values()):  # too extreme for the data: an error, not a guess
        smallest = min(int((groups[cal] == g).sum()) for g, (_, source) in eng.static[TAU].items() if source == "group")
        raise ValueError(f"not enough trades for this cost ratio: a 1-in-{1 / q_star:.0f} lending value needs about {1 / q_star:.0f} "
                         f"calibration trades in every group, the smallest has {smallest}")
    return eng


def unusual_last_trades(f: pd.DataFrame, eng: Engine) -> np.ndarray:
    """Bonds whose latest trade landed far from what the engine expected the day before: beyond its 95% range by more
    than the range's own width. A typo or a forced sale looks like this, and so does real news, so it is a flag to
    check and never changes a price. It matters because our price follows a bond's last trade closely."""
    last = f[f.anchor.notna()].groupby("bond_id").tail(1)
    lo, hi = eng.intervals(eng.predict(last), last)[ALPHAS[CONFIDENCE.index(0.95)]]
    y = last.y.to_numpy()
    return last.bond_id.to_numpy()[np.maximum(lo - y, y - hi) > hi - lo]


def count_comparables(m, day: int) -> np.ndarray:
    """For each bond: how many OTHER bonds of its rating traded in the days that set the rating index."""
    traded = np.isin(np.arange(len(m.bonds)), m.trades.bond_id[(m.trades.day >= day - features.INDEX_WINDOW) & (m.trades.day < day)])
    return pd.Series(traded).groupby(m.bonds.rating.to_numpy()).transform("sum").to_numpy() - traded


def evidence_grade(days_silent, has_issuer_bonds, comparables) -> np.ndarray:
    """How much a price has to lean on: its own trades, its issuer's other bonds and its rating group. NaN days = never
    traded. WEAK is where 90% ranges proved too narrow in thin markets. A label only: it never changes a price."""
    days = np.asarray(days_silent, dtype=float)
    weak = (np.asarray(comparables) < MIN_COMPARABLES) | (days > STALE_DAYS) | (np.isnan(days) & ~np.asarray(has_issuer_bonds))
    return np.where(weak, "WEAK", np.where(days <= FRESH_DAYS, "STRONG", "FAIR"))


def recent_misses(f: pd.DataFrame, eng: Engine, n_days: int) -> float | None:
    """Share of trades outside their 90% range over the last 3 trading days, or None with too few trades to say."""
    f = f[f.anchor.notna() & (f.day >= split_days(n_days)["t2"])]
    last = f[f.day.isin(np.sort(f.day.unique())[-ALARM_DAYS:])]
    if len(last) < ALARM_MIN_TRADES:
        return None
    lo, hi = eng.intervals(eng.predict(last), last)[ALPHAS[CONFIDENCE.index(0.9)]]
    return float(((last.y < lo) | (last.y > hi)).mean())


def market_alert(misses: float | None) -> str:
    """A whole-market alarm: too many bonds surprise us at once. Ranges widen by themselves but lag a few days, so a
    person should look. On real trades it fires from 6 March 2020 (COVID) and on 5 of 242 days in 2021-2025."""
    if misses is None or misses <= ALARM_SHARE:
        return ""
    return (f"Market alert: {misses:.0%} of trades in the last {ALARM_DAYS} trading days fell outside their 90% range (normal is about 10%). "
            "Prices and lending values may lag the market. Review before lending.")


def value_market(m, seed: int = 0, c_under: float = 1.0, c_over: float = 5.0) -> pd.DataFrame:
    """Price every bond on day m.n_days (the last curve date), using only trades before that day."""
    day = m.n_days
    f = features.build_features(m.bonds, m.trades, m.n_days, base_date=m.base_date)
    eng = fit(f, m.n_days, decision.critical_fractile(c_under, c_over), seed)
    today = m.date(day)
    live = np.array([b.issue_date <= today < b.maturity_date for b in m.bond_objs])
    q = features.build_features(m.bonds, m.trades, m.n_days, base_date=m.base_date,
                                queries=pd.DataFrame({"day": day, "bond_id": np.arange(len(m.bonds))}))
    ok = live & q.anchor.notna().to_numpy()
    check = ok & np.isin(np.arange(len(m.bonds)), unusual_last_trades(f, eng))
    comparables = count_comparables(m, day)
    grade = evidence_grade(q.raw_days_since_last, q.issuer_basis.notna(), comparables)
    out = pd.DataFrame({"bond_id": m.bonds.get("external_id", m.bonds.bond_id), "valuation_date": today,
                        "status": np.where(ok, "OK", np.where(live, "NO_TRADES_IN_RATING", "NOT_LIVE")),
                        "warning": np.where(check, "CHECK_LAST_TRADE", ""),
                        "days_since_last_trade": np.where(q.never_traded == 1, np.nan, q.raw_days_since_last),
                        "evidence": np.where(ok, grade, ""), "comparable_bonds": comparables})
    rows = q[ok]
    p = eng.predict(rows)
    lo, hi = eng.intervals(p, rows)[ALPHAS[CONFIDENCE.index(0.9)]]
    ids, days = rows.bond_id.to_numpy(), rows.day.to_numpy()
    cols = {"spread_bp": 1e4 * p[0.5].to_numpy(), "price": prices(m, ids, days, p[0.5].to_numpy()),
            "price_low_90": prices(m, ids, days, hi), "price_high_90": prices(m, ids, days, lo),
            "lending_value": prices(m, ids, days, eng.lending_spread(p, rows))}
    cols["haircut_pct"] = 100 * (1 - cols["lending_value"] / cols["price"])
    for name, v in cols.items():
        out.loc[ok, name] = v
    out.attrs["recent_misses"] = recent_misses(f, eng, m.n_days)
    return out
