"""Wires the stages together for one seed: simulate -> features -> LightGBM quantiles -> conformal
calibration -> lending decision -> metrics + report. Each stage lives in its own module."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from illiquid import conformal, decision, features
from illiquid.engine import ALPHAS, fit, prices, split_days
from illiquid.simulate import TIERS, make_market

C_UNDER, C_OVER = 1.0, 5.0
RECOVERY_DAYS = 5  # shock coverage is also reported from this many days after the jump
QUIET_STEP = 5  # quote every bond on every 5th test day
QUIET_BUCKETS = ("0-7 days", "8-30 days", "over 30 days", "never traded")


def _cov(lo, hi, y) -> float | None:
    return float(np.mean((y >= lo) & (y <= hi))) if len(y) else None


def _mae(p, y) -> float | None:
    return 1e4 * float(np.mean(np.abs(p - y))) if len(y) else None


def quiet_bonds(m, eng, n_days: int, first_day: int) -> dict:
    """Trades only show bonds that traded. Here EVERY bond is quoted on a grid of days and scored against its
    hidden true spread, grouped by how long it has been silent."""
    grid = pd.MultiIndex.from_product([range(first_day, n_days, QUIET_STEP), m.bonds.bond_id], names=["day", "bond_id"])
    q = features.build_features(m.bonds, m.trades, n_days, queries=grid.to_frame(index=False))
    q = q[q.anchor.notna()]
    p = eng.predict(q)
    med, (lo, hi) = p[0.5].to_numpy(), eng.intervals(p, q)[0.1]
    ids, days = q.bond_id.to_numpy(), q.day.to_numpy()
    true = m.true_spread(days, ids)
    carry = np.where(q.last_spread.isna(), q.index_level, q.last_spread)  # never traded -> rating index
    V = prices(m, ids, days, true)
    L = {"last_spread_repriced": prices(m, ids, days, carry), "model_median": prices(m, ids, days, med),
         "lending_value": prices(m, ids, days, eng.lending_spread(p, q))}
    silent = q.raw_days_since_last.to_numpy()
    masks = (silent <= 7, (silent > 7) & (silent <= 30), silent > 30, np.isnan(silent))
    out = {}
    for name, k in zip(QUIET_BUCKETS, masks):
        out[name] = {"n": int(k.sum()), "n_bonds": int(len(set(ids[k]))), "mae_model": _mae(med[k], true[k]),
                     "mae_last_trade": _mae(carry[k], true[k]), "coverage_90": _cov(lo[k], hi[k], true[k]),
                     "width_bp": 1e4 * float(np.mean((hi - lo)[k])) if k.any() else None,
                     "loss": {n: float(np.mean(decision.loss(v[k], V[k], C_UNDER, C_OVER))) if k.any() else None
                              for n, v in L.items()}}
    return out


def run_scenario(seed: int, n_bonds: int, n_days: int, shock_day: int | None) -> dict:
    m = make_market(seed, n_bonds, n_days, shock_day)
    f = features.build_features(m.bonds, m.trades, n_days)
    f["baseline_bucket"] = features.bucket_median_baseline(f)
    w = split_days(n_days)
    q_star = decision.critical_fractile(C_UNDER, C_OVER)
    eng = fit(f, n_days, q_star, seed)
    test = f[f.anchor.notna() & (f.day >= w["t2"])].copy()

    pt = eng.predict(test)
    ytest, ytrue = test.y.to_numpy(), m.true_spread(test.day.to_numpy(), test.bond_id.to_numpy())
    med = pt[0.5].to_numpy()
    tiers_test = test.tier_name.to_numpy()
    tier_masks = {t: tiers_test == t for t in TIERS}

    # ---- 1. point estimate vs baselines (bp)
    last_carry = np.where(np.isnan(test.last_spread), test.index_level, test.last_spread)
    preds = {"model_median": med, "last_trade_carry": last_carry, "rating_tenor_bucket": test.baseline_bucket.to_numpy()}
    mae = {name: {"vs_observed": _mae(p, ytest), "vs_true": _mae(p, ytrue),
                  "vs_true_by_tier": {t: _mae(p[k], ytrue[k]) for t, k in tier_masks.items()}}
           for name, p in preds.items()}

    # ---- 2. intervals: raw model, frozen conformal, daily-adjusted conformal
    sets = {"coverage_online": eng.intervals(pt, test, online=True),
            "coverage_static": eng.intervals(pt, test, online=False),
            "coverage_raw_lgbm": {a: (pt[a / 2].to_numpy(), pt[1 - a / 2].to_numpy()) for a in ALPHAS}}
    for lo, hi in sets["coverage_online"].values():  # invariant: lo <= point estimate <= hi
        assert np.all((lo <= med) & (med <= hi))
    b_ids, days = test.bond_id.to_numpy(), test.day.to_numpy()

    def summarize(intervals):
        res = {}
        for a, (lo, hi) in intervals.items():
            row = {g: {"coverage": _cov(lo[k], hi[k], ytest[k]),
                       "width_bp": 1e4 * float(np.mean((hi - lo)[k])) if k.any() else None,
                       "coverage_vs_true": _cov(lo[k], hi[k], ytrue[k]), "n": int(k.sum())}
                   for g, k in {"overall": np.ones(len(ytest), bool), **tier_masks}.items()}
            if shock_day is not None:
                k = days >= shock_day + RECOVERY_DAYS
                row["overall"]["coverage_after_recovery"] = _cov(lo[k], hi[k], ytest[k])
            res[str(round(1 - a, 10))] = row
        return res

    coverage = {name: summarize(s) for name, s in sets.items()}
    lo_s, hi_s = sets["coverage_online"][0.1]
    p_lo, p_hi = conformal.spread_to_price_interval(lo_s, hi_s, lambda s: prices(m, b_ids, days, s))
    coverage["coverage_online"]["0.9"]["overall"]["price_width"] = float(np.mean(p_hi - p_lo))

    # ---- 3. lending decision. V = value at the next trade (observed) and hidden true value.
    price_med = prices(m, b_ids, days, med)
    policies = {
        "a_last_traded_price": np.where(np.isnan(test.last_price), price_med, test.last_price),
        "a2_last_spread_repriced": np.where(np.isnan(test.last_spread), price_med, prices(m, b_ids, days, test.last_spread.to_numpy())),
        "b_model_median": price_med,
        "c_raw_quantile_q*": prices(m, b_ids, days, pt[eng.tau].to_numpy()),
        "d_static_conformal_q*": prices(m, b_ids, days, eng.lending_spread(pt, test, online=False)),
        "e_online_conformal_q*": prices(m, b_ids, days, eng.lending_spread(pt, test, online=True)),
    }
    V = {"vs_observed": test.clean_price.to_numpy(), "vs_true": prices(m, b_ids, days, ytrue)}
    dec = {"q_star": q_star, "c_under": C_UNDER, "c_over": C_OVER}
    for name, v in V.items():
        tab = decision.policy_table(v, policies, C_UNDER, C_OVER)
        ours = tab["e_online_conformal_q*"]["mean_loss"]
        for k in tab:
            tab[k]["e_reduction_pct"] = decision.pct_reduction(ours, tab[k]["mean_loss"])
        dec[name] = tab

    return {"windows": w, "n_train": eng.n_train, "n_cal": eng.n_cal, "n_test": len(test),
            "n_test_by_tier": {t: int(k.sum()) for t, k in tier_masks.items()},
            "never_traded_share_test": float(test.never_traded.mean()),
            "mae_bp": mae, **coverage, "quiet_bonds": quiet_bonds(m, eng, n_days, w["t2"]),
            "conformal_offsets": {str(k): {str(g): {"qhat_bp": 1e4 * v[0], "source": v[1]} for g, v in o.items()}
                                  for k, o in eng.static.items()}, "decision": dec}


def run(seed: int, out_dir: str, n_bonds: int = 400, n_days: int = 250) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w = split_days(n_days)
    shock_day = w["t2"] + (n_days - w["t2"]) // 2  # middle of the test window
    metrics = {"seed": seed, "n_bonds": n_bonds, "n_days": n_days, "shock_day": shock_day,
               "base": run_scenario(seed, n_bonds, n_days, None),
               "shock": run_scenario(seed, n_bonds, n_days, shock_day)}
    metrics = _clean(metrics)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    (out / "report.md").write_text(render_report(metrics))
    print_summary(metrics)
    return metrics


def _clean(x):
    """Round floats and turn NaN into null so metrics.json is stable and valid JSON."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else round(x, 6)
    return x


def _table(headers, rows) -> str:
    fmt = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def render_report(M: dict) -> str:
    L = [f"# Illiquid bond valuation report (seed {M['seed']})\n",
         f"{M['n_bonds']} bonds, {M['n_days']} days, shock on day {M['shock_day']}. "
         f"Walk-forward: train {M['base']['windows']['warmup']}-{M['base']['windows']['t1']}, "
         f"calibrate {M['base']['windows']['t1']}-{M['base']['windows']['t2']}, "
         f"test {M['base']['windows']['t2']}-{M['base']['windows']['end']}. Spreads in bp, prices per 100 face.\n"]
    for sc, title in (("base", "Base scenario"), ("shock", "Shock scenario (credit-spread jump inside test window)")):
        S = M[sc]
        L.append(f"\n## {title}\n")
        L.append(f"Test trades: {S['n_test']} (by tier {S['n_test_by_tier']}); "
                 f"{100 * S['never_traded_share_test']:.1f}% had no prior trade.\n")
        L.append("\n### Point estimate: MAE (bp)\n")
        L.append(_table(["method", "vs observed", "vs true", "true: liquid", "true: medium", "true: illiquid"],
                        [[k, v["vs_observed"], v["vs_true"], *[v["vs_true_by_tier"][t] for t in TIERS]]
                         for k, v in S["mae_bp"].items()]))
        for key, name in (("coverage_online", "conformal by days silent, adjusted daily (used)"), ("coverage_static", "conformal by days silent, frozen"),
                          ("coverage_raw_lgbm", "raw LightGBM quantiles (uncalibrated)")):
            L.append(f"\n### Interval coverage: {name}\n")
            rows = []
            for a, r in S[key].items():
                for grp in ("overall", *TIERS):
                    c = r[grp]
                    rows.append([f"{float(a):.0%}" if grp == "overall" else "", grp, c["n"], c["coverage"],
                                 c["width_bp"], c["coverage_vs_true"]])
            L.append(_table(["nominal", "group", "n", "coverage (observed)", "mean width bp", "coverage (true spread)"], rows))
            if sc == "shock":
                L.append(f"\n90% coverage from {RECOVERY_DAYS} days after the jump: {S[key]['0.9']['overall']['coverage_after_recovery']:.3f}\n")
        L.append("\n### Every bond quoted on a grid of days, by time since its last trade (vs hidden true spread)\n")
        L.append(_table(["silent for", "quotes", "bonds", "MAE model bp", "MAE last trade bp", "90% coverage", "width bp",
                         "loss: last spread", "loss: median", "loss: lending value"],
                        [[b, q["n"], q["n_bonds"], q["mae_model"], q["mae_last_trade"], q["coverage_90"], q["width_bp"], *q["loss"].values()]
                         for b, q in S["quiet_bonds"].items()]))
        D = S["decision"]
        for v, name in (("vs_observed", "observed next-trade price"), ("vs_true", "hidden true price")):
            L.append(f"\n### Lending decision, V = {name} (c_over={D['c_over']}, c_under={D['c_under']}, q*={D['q_star']:.4f})\n")
            L.append(_table(["policy", "mean loss / 100", "over-valued share", "mean L/V - 1 (%)", "loss cut by (e) (%)"],
                            [[k, r["mean_loss"], r["overvalue_rate"], r["mean_L_over_V_pct"], r["e_reduction_pct"]]
                             for k, r in D[v].items()]))
    return "".join(L)


def print_summary(M: dict) -> None:
    for sc in ("base", "shock"):
        S = M[sc]
        c90, mae = S["coverage_online"]["0.9"], S["mae_bp"]
        d = S["decision"]["vs_true"]
        print(f"[{sc}] MAE vs true (bp): model {mae['model_median']['vs_true']:.1f} | last-trade {mae['last_trade_carry']['vs_true']:.1f} "
              f"| bucket {mae['rating_tenor_bucket']['vs_true']:.1f}")
        print(f"[{sc}] 90% coverage: overall {c90['overall']['coverage']:.3f} " +
              " ".join(f"{t} {c90[t]['coverage']:.3f}(n={c90[t]['n']})" for t in TIERS if c90[t]['coverage'] is not None))
        if sc == "shock":
            print(f"[{sc}] 90% coverage from {RECOVERY_DAYS} days after the jump: adjusted {c90['overall']['coverage_after_recovery']:.3f} "
                  f"| frozen {S['coverage_static']['0.9']['overall']['coverage_after_recovery']:.3f}")
        print(f"[{sc}] loss/100 (vs true): " + ", ".join(f"{k.split('_')[0]} {v['mean_loss']:.3f}" for k, v in d.items()) +
              f" | (e) cuts a by {d['a_last_traded_price']['e_reduction_pct']:.0f}%, b by {d['b_model_median']['e_reduction_pct']:.0f}%")
    print("wrote report.md and metrics.json")
