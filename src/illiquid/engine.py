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
SMALL = 0.5  # an odd trade below half the bond's usual daily volume is called small
HOLD_FROM = 0.0005  # act on another bond's odd rise only if it moves a lending spread by 5 bp
NEWS_DAYS = 30  # how long one bond's odd fall warns about the issuer's silent bonds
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
        smallest = min(int((groups[cal] == g).sum()) for g, (_, source) in eng.static[TAU].items() if source == "group") if any(s == "group" for _, s in eng.static[TAU].values()) else int(cal.sum())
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


def _small_last_day(trades: pd.DataFrame) -> set:
    """Bonds whose volume on their last trading day was below half their usual (median) volume on the days before. Empty without sizes.
    On real trades in 2021-2025 an odd price on such a day bounced back far more often (scripts/odd_trades.py)."""
    if "size_cr" not in trades:
        return set()
    daily = trades.groupby(["bond_id", "day"], as_index=False).size_cr.sum(min_count=1)
    newest = daily.day == daily.groupby("bond_id").day.transform("max")
    last, usual = daily[newest].set_index("bond_id").size_cr, daily[~newest].groupby("bond_id").size_cr.median()
    return set(last.index[last < SMALL * usual.reindex(last.index)])  # no size on the last day: not judged


def last_trade_warnings(m, f: pd.DataFrame, eng: Engine) -> tuple[np.ndarray, np.ndarray]:
    """(warning, doubtful rise) for each bond; "" and False if its last trade looks normal. A single odd trade cannot say whether it is a mistake or
    news about the issuer, so the warning adds what the issuer's other bonds did in the 5 days up to it: their typical
    surprise was at least a quarter as large and in the same direction (MOVED), or it was not (CALM). No price changes.
    An odd price RISE is the costly mistake to lend on, so value_market does not (see held_lending_spread). An odd fall
    already lowers the lending value. It does warn about the issuer's bonds that have not traded since (ISSUER_FELL)."""
    issuer, out, rise = m.bonds.issuer_id.to_numpy(), np.full(len(m.bonds), "", dtype=object), np.zeros(len(m.bonds), dtype=bool)
    last_day = m.trades.groupby("bond_id").day.max().reindex(range(len(m.bonds)), fill_value=-1).to_numpy()
    fell, small = [], _small_last_day(m.trades)
    f = f[f.anchor.notna()]
    for b in unusual_last_trades(f, eng):
        day = f.day[f.bond_id == b].max()
        near = f[(issuer[f.bond_id] == issuer[b]) & f.day.between(day - features.INDEX_WINDOW, day)]
        surprise = (near.y - eng.predict(near)[0.5]).groupby(near.bond_id).last()
        others = surprise.drop(b)
        out[b] = "CHECK_LAST_TRADE" + ("" if others.empty else "_ISSUER_MOVED" if others.median() / surprise[b] >= 0.25 else "_ISSUER_CALM")
        out[b] += "_SMALL_SIZE" if b in small else ""
        if surprise[b] < 0:  # spread down = price up
            rise[b] = True
        elif day >= m.n_days - NEWS_DAYS and "CALM" not in out[b]:
            fell.append((issuer[b], day))
    for company, day in fell:
        out[(out == "") & (issuer == company) & (last_day < day)] = "ISSUER_FELL"
    out[(out == "") & _leans_on(m, rise)] = "ISSUER_ROSE"
    return out, rise


def _without_last_trades(m, bonds: np.ndarray) -> pd.DataFrame:
    """All trades except the last day's trades of these bonds."""
    last_day = m.trades.groupby("bond_id").day.transform("max")
    return m.trades[~(np.isin(m.trades.bond_id, np.flatnonzero(bonds)) & (m.trades.day == last_day))]


def _leans_on(m, odd: np.ndarray) -> np.ndarray:
    """Never-traded bonds whose issuer has one of these bonds: their price starts from the issuer's other bonds."""
    never = ~np.isin(np.arange(len(m.bonds)), m.trades.bond_id)
    return never & np.isin(m.bonds.issuer_id, m.bonds.issuer_id[odd])


def held_lending_spread(m, eng: Engine, rise: np.ndarray) -> np.ndarray:
    """If any bond's last trade is a doubtful rise: every bond's lending spread as if those trades had never happened (else all NaN).
    The bond itself then counts as silent since the trade before. The others matter because one bond's trades can move its whole
    rating group. A normal trade on any later day ends it, and so would the same mistake repeated on another day."""
    out = np.full(len(m.bonds), np.nan)
    if rise.any():
        q = features.build_features(m.bonds, _without_last_trades(m, rise), m.n_days, base_date=m.base_date,
                                    queries=pd.DataFrame({"day": m.n_days, "bond_id": np.arange(len(m.bonds))}))
        q = q[q.anchor.notna()]
        out[q.bond_id] = eng.lending_spread(eng.predict(q), q)
    return out


def unreliable_ratings(m, odd: np.ndarray) -> np.ndarray:
    """Bonds whose rating group's level rests on at most 3 bonds, one of them with an odd last trade. That one trade could move every
    price in the group, so none of them gets a value. The level is the median of the last 5 days with any trade in the group."""
    rating, out = m.bonds.rating.to_numpy(), np.zeros(len(m.bonds), dtype=bool)
    last_day = m.trades.groupby("bond_id").day.max().reindex(range(len(m.bonds)), fill_value=-1).to_numpy()
    for r in np.unique(rating[odd]):
        group = rating == r
        t = min(m.n_days - 1, last_day[group].max() + features.INDEX_WINDOW - 1)  # later days carry this one forward
        basis = group & (last_day > t - features.INDEX_WINDOW)
        out |= group & (basis.sum() <= MIN_COMPARABLES) & (basis & odd).any()
    return out


def count_comparables(m, day: int) -> np.ndarray:
    """For each bond: how many OTHER bonds of its rating traded in the days that set the rating index."""
    traded = np.isin(np.arange(len(m.bonds)), m.trades.bond_id[(m.trades.day >= day - features.INDEX_WINDOW) & (m.trades.day < day)])
    return pd.Series(traded).groupby(m.bonds.rating.to_numpy()).transform("sum").to_numpy() - traded


def has_fresh_siblings(m) -> np.ndarray:
    """Whether at least 2 other bonds of the same issuer traded in the last 120 days: one alone may carry one slip."""
    last_day = m.trades.groupby("bond_id").day.max().reindex(range(len(m.bonds)), fill_value=-STALE_DAYS - 1).to_numpy()
    fresh = pd.Series(m.n_days - last_day <= STALE_DAYS)
    return fresh.groupby(m.bonds.issuer_id.to_numpy()).transform("sum").to_numpy() - fresh.to_numpy() >= 2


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
    person should look. On real trades it is on from 5 March 2020 (COVID, the first day tested) and on 5 of 242 days in 2021-2025."""
    if misses is None or misses <= ALARM_SHARE:
        return ""
    return (f"Market alert: {misses:.0%} of trades in the last {ALARM_DAYS} trading days fell outside their 90% range (normal is about 10%). "
            "Prices and lending values may lag the market. Review before lending.")


def feed_alert(trades: pd.DataFrame, n_days: int) -> str:
    """A quiet market and a broken trade feed look the same in the file, so say it instead of calling the market normal:
    no trade for over a week, or the last week has under a quarter of the usual number (average of the 8 weeks before)."""
    age = n_days - trades.day
    week, usual = int((age <= 7).sum()), float(((age > 7) & (age <= 63)).sum()) / 8
    if week and not (usual >= 20 and week < usual / 4):
        return ""
    return (f"Trade data alert: {week} trades in the last 7 days, against about {usual:.0f} in a usual week; the newest is {age.min()} days old. "
            "Check the data feed before using these values.")


def curve_alert(m) -> str:
    """Curve parameters never repeat exactly on a new day, so the same curve for 5 days or more (longer than a holiday weekend)
    means it stopped updating. Rate moves since then would be read as credit news."""
    curve = m.curve[["b0", "b1", "b2", "tau"]].to_numpy()
    same = (curve == curve[-1]).all(axis=1)
    days = len(same) - 1 - (np.flatnonzero(~same).max() + 1 if (~same).any() else 0)
    return "" if days < 5 else f"Government curve alert: the curve has not changed for {days} days. Update curve.csv before using these values."


def dirty_looking(m, f: pd.DataFrame, eng: Engine) -> np.ndarray:
    """Bonds whose last price is above the expected one by about the accrued interest (at least 1 point): perhaps entered with the
    interest included. Noise can match it by chance, so this only explains a trade already flagged as odd. One such trade stands out; a bond always entered that way does not."""
    last = f[f.anchor.notna()].groupby("bond_id").tail(1)
    ids, days = last.bond_id.to_numpy(), last.day.to_numpy()
    extra = last.clean_price.to_numpy() - prices(m, ids, days, eng.predict(last)[0.5].to_numpy())
    accrued = np.array([pricing.accrued(m.bond_objs[b], m.date(d)) for b, d in zip(ids, days)])
    out = np.zeros(len(m.bonds), dtype=bool)
    out[ids] = (accrued >= 1) & (np.abs(extra - accrued) < np.maximum(0.25 * accrued, 0.3))
    return out


def withheld(m) -> np.ndarray:
    """Why a bond gets no value after bad news about its issuer, "" if it does. Our price starts from the last trade, so it
    knows nothing of news since then: no value until the bond itself trades on a later day. After a default no bond of the
    issuer is valued at all: what each is worth then depends on its seniority and security, which we do not know."""
    out = np.full(len(m.bonds), "", dtype=object)
    if m.events is not None:
        issuer = m.bonds.issuer_id.to_numpy()
        last_day = m.trades.groupby("bond_id").day.max().reindex(range(len(m.bonds))).fillna(-np.inf).to_numpy()
        for e in m.events.itertuples():
            out[(issuer == e.issuer_id) & (last_day <= e.day) & (out == "")] = "NEWS_SINCE_LAST_TRADE"
        out[np.isin(issuer, m.events.issuer_id[m.events.event == "DEFAULT"])] = "ISSUER_DEFAULT"
    return out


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
    comparables = count_comparables(m, day)
    misses, feed = recent_misses(f, eng, m.n_days), " ".join(filter(None, [feed_alert(m.trades, m.n_days), curve_alert(m)]))
    # in a crisis all bonds move together, so many comparables are no comfort: on COVID alert days even STRONG ranges covered 65%
    grade = "WEAK" if market_alert(misses) or feed else evidence_grade(q.raw_days_since_last, has_fresh_siblings(m), comparables)
    warning, rise = last_trade_warnings(m, f, eng)
    warning[rise & dirty_looking(m, f, eng)] = "CHECK_LAST_TRADE_LOOKS_DIRTY"
    out = pd.DataFrame({"bond_id": m.bonds.get("external_id", m.bonds.bond_id), "valuation_date": today,
                        "status": np.where(ok, "OK", np.where(live, "NO_TRADES_IN_RATING", "NOT_LIVE")),
                        "warning": np.where(ok, warning, ""),
                        "days_since_last_trade": np.where(q.never_traded == 1, np.nan, q.raw_days_since_last),
                        "evidence": np.where(ok, grade, ""), "comparable_bonds": comparables})
    rows = q[ok]
    p = eng.predict(rows)
    lo, hi = eng.intervals(p, rows)[ALPHAS[CONFIDENCE.index(0.9)]]
    ids, days = rows.bond_id.to_numpy(), rows.day.to_numpy()
    lend = eng.lending_spread(p, rows)
    held, from_bp = held_lending_spread(m, eng, rise)[ids], np.where((rise | _leans_on(m, rise))[ids], 0, HOLD_FROM)
    safe = np.where(held > lend + from_bp, held, lend)  # held is NaN when there is nothing to hold: the comparison is False
    out["lending_held"] = False
    out.loc[ok, "lending_held"] = safe > lend
    out.loc[out.lending_held & (out.warning == ""), "warning"] = "PEERS_ROSE"
    cols = {"spread_bp": 1e4 * p[0.5].to_numpy(), "price": prices(m, ids, days, p[0.5].to_numpy()),
            "price_low_90": prices(m, ids, days, hi), "price_high_90": prices(m, ids, days, lo),
            "lending_value": prices(m, ids, days, safe)}
    cols["haircut_pct"] = 100 * (1 - cols["lending_value"] / cols["price"])
    for name, v in cols.items():
        out.loc[ok, name] = v
    no_value = withheld(m)
    no_value[(no_value == "") & unreliable_ratings(m, np.array([w.startswith("CHECK") for w in warning]))] = "RATING_LEVEL_UNRELIABLE"
    stop = ok & (no_value != "")
    out.loc[stop, "status"] = no_value[stop]
    out.loc[stop, [*cols]] = np.nan
    out.loc[stop, ["warning", "evidence"]] = ""
    out.loc[stop, "lending_held"] = False
    out.attrs.update(recent_misses=misses, feed_alert=feed)
    return out
