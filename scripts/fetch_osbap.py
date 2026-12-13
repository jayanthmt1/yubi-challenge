# /// script
# requires-python = ">=3.11"
# dependencies = ["duckdb==1.4.2", "pandas==2.3.3"]
# ///
"""Rebuild data/real from the public OSBAP daily panel (reads ~300 MB):  uv run scripts/fetch_osbap.py

Source: Dickerson, Robotti, Rossetti (2026), Open Source Bond Asset Pricing, CC BY 4.0.
Bonds are a random draw that uses only the 120 days BEFORE each window. CUSIPs are replaced by plain numbers."""
import datetime as dt
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

URL = ("https://huggingface.co/datasets/OpenBondAssetPricing/CorporateBonds/resolve/"
       "a287eef0d09d12bd37d9d176fb9e39d6389b6e8a/daily/daily_panel/stage1_daily_panel_2026.parquet")
WINDOWS = {"covid_2020": "2020-05-15", "2021": "2021-12-31", "2022": "2022-12-31", "2023": "2023-12-31",
           "2024": "2024-12-31", "2025": "2025-11-28"}  # name: last day; each window is 365 days
N_BONDS, DAYS, FORMATION = 2000, 365, 120
INDUSTRY = {11: "FIN", 8: "INFRA", 4: "PSU", 2: "MFG", 3: "MFG", 5: "MFG"}  # five groups reuse the engine's slots
OUT = Path(__file__).parents[1] / "data" / "real"

with tempfile.TemporaryDirectory() as tmp:
    db = duckdb.connect()
    db.execute("install httpfs; load httpfs; set preserve_insertion_order=false")
    db.execute(f"""copy (select cusip_id id, trd_exctn_dt::date d, credit_spread s, mod_dur dur, bond_maturity mat,
        bond_amt_outstanding amt, ff12num ind, qvolume q from read_parquet('{URL}')
        where trd_exctn_dt >= '2019-01-01' and credit_spread is not null) to '{tmp}/x.parquet'""")
    for name, last in WINDOWS.items():
        end = dt.date.fromisoformat(last)
        start = end - dt.timedelta(days=DAYS - 1)
        form = start - dt.timedelta(days=FORMATION)
        b = db.execute(f"""select id, median(s) med, count(*) k, last(amt order by d) amt, last(ind order by d) ind,
            last(mat order by d) mat, max(d) seen from '{tmp}/x.parquet' where d >= '{form}' and d < '{start}'
            group by id having count(*) >= 2 and median(s) between 0 and 0.10 order by md5(id || '1') limit {N_BONDS}""").df()
        db.register("ids", pd.DataFrame({"id": b.id.astype(object), "bond_id": np.arange(len(b))}))
        t = db.execute(f"""select date_diff('day', date '{start}', d) as day, bond_id, round(s * 1e4, 2) spread_bp,
            round(dur, 2) duration, round(q, 3) volume from '{tmp}/x.parquet' join ids using (id) where d between '{start}' and '{end}'
            order by 1, 2""").df()
        bonds = pd.DataFrame({
            "bond_id": np.arange(len(b)), "issuer_id": pd.factorize(b.id.str[:6])[0],
            "risk_group": np.searchsorted(b.med.quantile([.25, .5, .75]).to_numpy(), b.med),  # 0 safest .. 3 riskiest
            "industry": [INDUSTRY.get(int(i), "NBFC") for i in b.ind],
            "share_of_days_traded": (b.k / FORMATION).round(3), "issue_size": b.amt.clip(lower=1),
            "maturity_date": [(pd.Timestamp(s) + pd.Timedelta(days=round(m * 365))).date() for s, m in zip(b.seen, b.mat)]})
        OUT.mkdir(parents=True, exist_ok=True)
        bonds.assign(window_start=start).to_csv(OUT / f"{name}_bonds.csv", index=False)
        t.to_csv(OUT / f"{name}_trades.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        print(name, start, end, len(bonds), "bonds", len(t), "bond-days")
