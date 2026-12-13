"""Split conformal prediction: CQR intervals, one calibration per group (days silent), one-sided offsets,
and the daily adjustment."""
import math

import numpy as np

MIN_GROUP = 30  # fewer calibration points than this in a group -> use the pooled scores
POOLED = "__pooled__"


def conformal_quantile(scores, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score; +inf if that rank exceeds n (too little data)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = math.ceil(round((n + 1) * (1 - alpha), 9))  # round guards float noise like 10.000000000000002
    return math.inf if k > n else float(s[k - 1])


def cqr_scores(lo, hi, y):
    """Conformalized quantile regression score: how far y is outside [lo, hi] (negative if inside)."""
    return np.maximum(np.asarray(lo) - np.asarray(y), np.asarray(y) - np.asarray(hi))


def group_offsets(scores, groups, alpha: float, min_n: int = MIN_GROUP) -> dict:
    """Mondrian calibration: {group: (offset, source)} with source 'group' or 'pooled', plus the pooled one."""
    scores, groups = np.asarray(scores, dtype=float), np.asarray(groups)
    pooled = conformal_quantile(scores, alpha)
    out = {POOLED: (pooled, "pooled")}
    for g in np.unique(groups):
        s = scores[groups == g]
        out[g] = (conformal_quantile(s, alpha), "group") if len(s) >= min_n else (pooled, "pooled")
    return out


def offsets_for(groups, offsets: dict) -> np.ndarray:
    """Per-row offset; a group never seen in calibration gets the pooled offset."""
    return np.array([offsets.get(g, offsets[POOLED])[0] for g in groups])


def track_offsets(scores, days, groups, alpha: float, start: dict, first_day: int, n_days: int, lr: float = 1.0) -> dict:
    """Keep the offsets honest when the market changes (online quantile tracking).

    After each day: missed more often than alpha -> widen; less often -> tighten.
    Returns {group: array}, where array[d] is the offset in force on day d and uses only days before d.
    lr = 1 was chosen on seeds 101-106 as the smallest step that regains 90% coverage within 5 days of a crash."""
    scores, days, groups = np.asarray(scores, dtype=float), np.asarray(days), np.asarray(groups)
    out = {}
    for g, (q0, source) in start.items():
        mine = np.ones(len(scores), bool) if g == POOLED else groups == g
        past = days < first_day
        step = lr * float(np.std(scores[past & (mine if source == "group" else True)]))
        path = np.full(n_days + 1, float(q0))
        for d in range(first_day, n_days):
            today = scores[mine & (days == d)]
            miss = np.mean(today > path[d]) - alpha if len(today) else 0.0
            path[d + 1] = path[d] + step * miss
        out[g] = path
    return out


def widen(lo, med, hi, q):
    """CQR interval [lo - q, hi + q], forced to contain the median (only ever widens vs plain CQR)."""
    return np.minimum(lo - q, med), np.maximum(hi + q, med)


def nest_intervals(intervals: dict) -> dict:
    """{alpha: (lo, hi)} -> nested so a higher confidence (smaller alpha) is never narrower."""
    out, run_lo, run_hi = {}, None, None
    for a in sorted(intervals, reverse=True):  # narrowest first
        lo, hi = intervals[a]
        run_lo = lo if run_lo is None else np.minimum(lo, run_lo)
        run_hi = hi if run_hi is None else np.maximum(hi, run_hi)
        out[a] = (run_lo, run_hi)
    return out


def spread_to_price_interval(lo_spread, hi_spread, price_fn):
    """Price falls as spread rises, so the LOW price comes from the HIGH spread."""
    return price_fn(hi_spread), price_fn(lo_spread)
