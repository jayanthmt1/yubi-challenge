"""LightGBM quantile regression on the spread correction. Small and deterministic."""
from concurrent.futures import ThreadPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

N_ROUNDS = 150


def _params(q: float, seed: int) -> dict:
    return dict(objective="quantile", alpha=q, learning_rate=0.05, num_leaves=15, min_data_in_leaf=20,
                lambda_l2=1.0, seed=seed, deterministic=True, force_col_wise=True, num_threads=1,
                verbose=-1)


def fit_quantile_models(X: pd.DataFrame, y: np.ndarray, quantiles, seed: int = 0) -> dict:
    """One booster per quantile level -> {q: Booster}."""
    quantiles = list(quantiles)
    fit = lambda q: lgb.train(_params(q, seed), lgb.Dataset(X, label=y), num_boost_round=N_ROUNDS)
    with ThreadPoolExecutor() as pool:  # the models are independent and each is single-threaded, so results do not change
        return dict(zip(quantiles, pool.map(fit, quantiles)))


def predict_quantiles(models: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Columns = quantile levels (ascending). Each row is sorted, so predictions never cross
    (lo <= median <= hi) even though each quantile is a separate model."""
    qs = sorted(models)
    raw = np.column_stack([models[q].predict(X) for q in qs])
    return pd.DataFrame(np.sort(raw, axis=1), columns=qs, index=X.index)
