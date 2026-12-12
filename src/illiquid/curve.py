"""Government zero curve: Nelson-Siegel, continuously compounded, t in years."""
import numpy as np
import pandas as pd

START_PARAMS = (0.072, -0.010, 0.005, 2.0)  # b0 level, b1 slope, b2 curvature, tau (Indian G-sec-like)
DAILY_SD = (0.0003, 0.0003, 0.0005, 0.0)   # per-day random-walk volatility of each parameter


def ns_yield(t, b0, b1, b2, tau):
    """y(t) = b0 + b1*f + b2*(f - e^{-t/tau}),  f = (1 - e^{-t/tau}) / (t/tau).

    As t -> 0, f -> 1 so y -> b0 + b1; expm1 keeps that limit numerically stable."""
    x = np.maximum(np.asarray(t, dtype=float), 1e-8) / tau
    f = -np.expm1(-x) / x
    return b0 + b1 * f + b2 * (f - np.exp(-x))


def make_curve(rng: np.random.Generator, n_days: int) -> pd.DataFrame:
    """One row per day (day, b0, b1, b2, tau): seeded random walk around START_PARAMS."""
    steps = rng.normal(size=(n_days, 4)) * np.array(DAILY_SD)
    steps[0] = 0.0
    params = np.array(START_PARAMS) + np.cumsum(steps, axis=0)
    params[:, 0] = np.clip(params[:, 0], 0.03, 0.12)  # keep the level sane
    df = pd.DataFrame(params, columns=["b0", "b1", "b2", "tau"])
    df.insert(0, "day", np.arange(n_days))
    return df
