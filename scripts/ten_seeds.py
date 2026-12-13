"""Rebuild the simulated averages in the README (seeds 301-310):  PYTHONPATH=src uv run --frozen python scripts/ten_seeds.py"""
import numpy as np

from illiquid.pipeline import run_scenario

SEEDS, BONDS, DAYS, SHOCK_DAY = range(301, 311), 400, 250, 225

for name, shock in (("calm", None), ("crash", SHOCK_DAY)):
    runs = [run_scenario(s, BONDS, DAYS, shock) for s in SEEDS]
    mean = lambda f: np.mean([f(r) for r in runs])
    print(f"\n{name}")
    for k in ("coverage_raw_lgbm", "coverage_static", "coverage_online"):
        c = [r[k]["0.9"]["overall"] for r in runs]
        late = f", from day 5 after {np.mean([x['coverage_after_recovery'] for x in c]):.1%}" if shock else ""
        print(f"  {k:22} {np.mean([x['coverage'] for x in c]):.1%} (worst {min(x['coverage'] for x in c):.1%}, best {max(x['coverage'] for x in c):.1%}){late}")
    for p in runs[0]["decision"]["vs_true"]:
        print(f"  loss {p:26} {mean(lambda r: r['decision']['vs_true'][p]['mean_loss']):.3f}")
    for b in runs[0]["quiet_bonds"]:
        q = [r["quiet_bonds"][b] for r in runs if r["quiet_bonds"][b]["n"]]
        a = lambda k: np.mean([x[k] for x in q])
        print(f"  silent {b:13} error ours {a('mae_model'):.1f}, last trade {a('mae_last_trade'):.1f}, loss ours "
              f"{np.mean([x['loss']['lending_value'] for x in q]):.2f}, last spread {np.mean([x['loss']['last_spread_repriced'] for x in q]):.2f}")
