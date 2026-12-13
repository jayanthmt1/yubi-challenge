"""Lending decision: pick the collateral value L that minimises expected asymmetric loss (newsvendor)."""
import numpy as np


def critical_fractile(c_under: float, c_over: float) -> float:
    """q* = c_under / (c_under + c_over). Optimal L is the q*-quantile of the true value V."""
    if not (0 < c_under < np.inf and 0 < c_over < np.inf):  # written so that NaN fails too
        raise ValueError("costs must be positive numbers")
    if not 1e-4 <= c_over / c_under <= 1e4:
        raise ValueError("the cost ratio must be between 1:10,000 and 10,000:1")
    return c_under / (c_under + c_over)


def loss(L, V, c_under: float = 1.0, c_over: float = 5.0):
    """Over-lending (L > V) costs c_over per point; under-lending (L < V) costs c_under per point."""
    L, V = np.asarray(L, dtype=float), np.asarray(V, dtype=float)
    return c_over * np.maximum(L - V, 0.0) + c_under * np.maximum(V - L, 0.0)


def policy_table(V, policies: dict, c_under: float = 1.0, c_over: float = 5.0) -> dict:
    """Per policy: mean loss, share of loans valued above the true value, mean L/V - 1 (%)."""
    V = np.asarray(V, dtype=float)
    return {name: {"mean_loss": float(np.mean(loss(L, V, c_under, c_over))),
                   "overvalue_rate": float(np.mean(np.asarray(L) > V)),
                   "mean_L_over_V_pct": float(100 * np.mean(np.asarray(L) / V - 1))}
            for name, L in policies.items()}


def pct_reduction(new_loss: float, base_loss: float) -> float:
    return 100.0 * (base_loss - new_loss) / base_loss
