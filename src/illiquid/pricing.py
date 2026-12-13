"""Fixed-coupon bond pricing off the Nelson-Siegel curve plus a credit spread.

Conventions: price per 100 face, ACT/365F year fractions, continuous compounding,
a coupon paid ON the valuation date is already paid (accrued = 0 that day)."""
import bisect
import calendar
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from illiquid.curve import ns_yield

DAYS_IN_YEAR = 365.0
VALID_FREQUENCIES = (1, 2, 4)
SPREAD_BRACKET = (-0.05, 0.60)  # search range for the implied spread (-500bp .. 6000bp)


@dataclass(frozen=True)
class Bond:
    coupon: float  # annual rate, e.g. 0.085
    frequency: int  # coupons per year
    issue_date: date
    maturity_date: date

    def __post_init__(self):
        if not self.coupon >= 0:
            raise ValueError(f"coupon must be >= 0, got {self.coupon}")
        if self.frequency not in VALID_FREQUENCIES:
            raise ValueError(f"frequency must be in {VALID_FREQUENCIES}, got {self.frequency}")
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be after issue_date")


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + months, 12)
    return date(y, m + 1, min(d.day, calendar.monthrange(y, m + 1)[1]))


@lru_cache(maxsize=None)
def _schedule(bond: Bond) -> tuple:
    """Coupon dates ascending; built backwards from maturity, first one is <= issue_date."""
    step = 12 // bond.frequency
    dates, k = [bond.maturity_date], 1
    while dates[-1] > bond.issue_date:
        dates.append(_add_months(bond.maturity_date, -step * k))
        k += 1
    return tuple(reversed(dates))


def _check(bond: Bond, valuation_date: date) -> None:
    if valuation_date >= bond.maturity_date:
        raise ValueError(f"valuation date {valuation_date} is not before maturity {bond.maturity_date}")
    if valuation_date < bond.issue_date:
        raise ValueError(f"valuation date {valuation_date} is before issue {bond.issue_date}")


def cashflows(bond: Bond, valuation_date: date):
    """Future cashflows strictly after valuation_date -> (times in years, amounts per 100 face)."""
    _check(bond, valuation_date)
    sched = _schedule(bond)
    future = sched[bisect.bisect_right(sched, valuation_date):]
    times = np.array([(d - valuation_date).days / DAYS_IN_YEAR for d in future])
    amounts = np.full(len(future), 100.0 * bond.coupon / bond.frequency)
    amounts[-1] += 100.0  # principal at maturity
    return times, amounts


def accrued(bond: Bond, valuation_date: date) -> float:
    """Accrued interest = 100 * coupon * (days since last coupon)/365."""
    _check(bond, valuation_date)
    sched = _schedule(bond)
    prev = sched[bisect.bisect_right(sched, valuation_date) - 1]
    return 100.0 * bond.coupon * (valuation_date - prev).days / DAYS_IN_YEAR


def _discount(times, amounts, curve_params, spread) -> float:
    return float(np.sum(amounts * np.exp(-(ns_yield(times, *curve_params) + spread) * times)))


def dirty_price(bond: Bond, valuation_date: date, curve_params, spread: float) -> float:
    """Sum of CF * exp(-(y(t) + spread) * t)."""
    times, amounts = cashflows(bond, valuation_date)
    return _discount(times, amounts, curve_params, spread)


def clean_price(bond: Bond, valuation_date: date, curve_params, spread: float) -> float:
    return dirty_price(bond, valuation_date, curve_params, spread) - accrued(bond, valuation_date)


def spread_from_clean_price(bond: Bond, valuation_date: date, curve_params, price: float) -> float:
    """Invert clean price -> spread. Price is strictly decreasing in spread, so brentq is safe."""
    times, amounts = cashflows(bond, valuation_date)
    acc = accrued(bond, valuation_date)

    def gap(s):
        return _discount(times, amounts, curve_params, s) - acc - price

    lo, hi = SPREAD_BRACKET
    if gap(lo) * gap(hi) > 0:
        raise ValueError(f"price {price:.4f} not bracketed by spreads {SPREAD_BRACKET}")
    return brentq(gap, lo, hi, xtol=1e-12)


# ---- the same maths for many rows at once. The functions above stay as the reference the tests compare against.
CHUNK = 20_000  # rows per block, to bound memory


class BatchPricer:
    """Prices and implied spreads for many (bond, date) rows. A row whose date is outside the bond's life gives NaN."""

    def __init__(self, bonds):
        scheds = [_schedule(b) for b in bonds]
        width = max(map(len, scheds), default=1)
        self.dates = np.zeros((len(bonds), width))  # coupon dates as day numbers; 0 = padding, always in the past
        for row, s in zip(self.dates, scheds):
            row[:len(s)] = [d.toordinal() for d in s]
        self.issue, self.maturity = (np.array([getattr(b, f).toordinal() for b in bonds], dtype=float) for f in ("issue_date", "maturity_date"))
        self.coupon = np.array([100.0 * b.coupon for b in bonds])
        self.frequency = np.array([b.frequency for b in bonds], dtype=float)

    def _rows(self, ids, ordinals, curves):
        """Cashflow times (0 if paid), curve-discounted amounts, accrued interest, and which rows are valid."""
        sched, day = self.dates[ids], ordinals[:, None]
        future = sched > day
        t = np.where(future, (sched - day) / DAYS_IN_YEAR, 0.0)
        amount = np.where(future, (self.coupon / self.frequency)[ids][:, None], 0.0) + 100.0 * (sched == self.maturity[ids][:, None])
        value = amount * np.exp(-ns_yield(t, *(c[:, None] for c in curves.T)) * t)
        accrued_ = self.coupon[ids] * (ordinals - np.where(future, 0.0, sched).max(axis=1)) / DAYS_IN_YEAR
        return t, value, accrued_, (ordinals >= self.issue[ids]) & (ordinals < self.maturity[ids])

    def _blocks(self, ids, ordinals, curves, x):
        ids, ordinals, curves, x = np.asarray(ids), np.asarray(ordinals, dtype=float), np.asarray(curves, dtype=float), np.asarray(x, dtype=float)
        for i in range(0, len(ids), CHUNK):
            k = slice(i, i + CHUNK)
            yield k, x[k], *self._rows(ids[k], ordinals[k], curves[k])

    def clean_prices(self, ids, ordinals, curves, spreads) -> np.ndarray:
        out = np.empty(len(ids))
        for k, s, t, value, acc, ok in self._blocks(ids, ordinals, curves, spreads):
            out[k] = np.where(ok, (value * np.exp(-s[:, None] * t)).sum(axis=1) - acc, np.nan)
        return out

    def spreads(self, ids, ordinals, curves, clean) -> np.ndarray:
        """Newton's method from the low end of the bracket. Price falls and flattens as spread rises, so each step
        moves towards the answer and never past it. No answer inside the bracket -> NaN."""
        lo, hi = SPREAD_BRACKET
        out = np.empty(len(ids))
        for k, price, t, value, acc, ok in self._blocks(ids, ordinals, curves, clean):
            target = price + acc
            worth = lambda s: (value * np.exp(-s[:, None] * t))
            edge = np.ones(len(target))
            ok = ok & (worth(lo * edge).sum(axis=1) >= target) & (worth(hi * edge).sum(axis=1) <= target)
            s = lo * edge
            for _ in range(50):
                pv = worth(s)
                step = np.where(ok, (pv.sum(axis=1) - target) / np.maximum((pv * t).sum(axis=1), 1e-300), 0.0)
                s = s + step
                if np.abs(step).max(initial=0.0) < 1e-13:
                    break
            out[k] = np.where(ok & (np.abs(step) < 1e-9), s, np.nan)  # never return an answer that did not settle
        return out
