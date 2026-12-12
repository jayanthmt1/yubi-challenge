# Problem 2: Illiquid Bond Valuation with a Cost-Optimal Lending Decision

Prices bonds that rarely trade. For each bond it gives a **price**, a **90% range** that adjusts daily when the market
changes, and the number a lender acts on: a **lending value**, set where the cost of valuing too high balances the cost
of valuing too low.

## Run (one command)
```bash
make run          # Docker: build, 49 tests, full backtest, then price 400 sample bonds (27 s measured, 3 min allowed)
make run SEED=7   # same, on a market never used during development
make value DATA=/path/to/folder   # price your own bonds
```
Without Docker (needs [uv](https://docs.astral.sh/uv/)): `make local-test`, `make local-run`, `make local-value DATA=...`.
Results go to `reports/`: `report.md` (tables), `metrics.json`, `valuations.csv` (one row per bond).

## Price your own data
Put three CSV files in one folder. [data/sample](data/sample) is a working example.

| file | columns |
|---|---|
| `bonds.csv` | `bond_id, issuer_id, rating, sector, coupon, frequency, issue_date, maturity_date, issue_size_cr, liquidity_tier` |
| `trades.csv` | `date, bond_id, clean_price` (per 100 face) |
| `curve.csv` | `date, b0, b1, b2, tau` (Nelson-Siegel, continuous compounding) |

- Dates are `YYYY-MM-DD`; `coupon` is a fraction (0.085 = 8.5%); `frequency` is 1, 2 or 4.
- `rating`: AAA, AA, A, BBB. `sector`: FIN, NBFC, INFRA, PSU, MFG. `liquidity_tier`: liquid, medium, illiquid.
- The last curve date is the valuation date. Only trades **before** it are used. Missing curve days carry the last curve.
- A bad cell stops the run and names its file and line. Fewer than 200 training or 30 calibration trades is an error.
- Matured or unissued bonds get status `NOT_LIVE`; a rating with no trades at all gets `NO_TRADES_IN_RATING`.

Change the lender's costs with `python -m illiquid value --data DIR --c-over 10 --c-under 1`.

## Execution flow
```
bonds.csv, trades.csv, curve.csv                 or   simulate.make_market(seed) with a hidden true price
              └───────────────┬──────────────────────────────┘
        features: what was known the day before (no look-ahead)
                              │
        engine.fit:  train days 20-150 │ calibrate 150-200 │ then adjust daily
          LightGBM quantiles of the spread ─> conformal offset per liquidity tier
                              │
        price = government curve + spread  │  90% range  │  lending value at q* = c_under/(c_under+c_over)
                              │
        pipeline: backtest against baselines ─> report.md      engine.value_market ─> valuations.csv
```

| file | role |
|---|---|
| `curve.py`, `pricing.py` | Nelson-Siegel curve; cash flows, accrued interest, price from spread and back |
| `simulate.py`, `data_io.py` | synthetic market; reading and checking CSV files |
| `features.py`, `model.py` | point-in-time features; LightGBM quantiles that never cross |
| `conformal.py` | calibrated ranges per tier, and the daily adjustment |
| `decision.py` | critical fractile and the asymmetric loss |
| `engine.py`, `pipeline.py` | the one engine behind both commands; backtest and report |

## Results
Average of 10 fresh seeds (201-210), each with 400 bonds and 250 days, tested on the last 50 days. The only setting tuned
by search, the size of the daily adjustment, was chosen on other seeds (101-106). The crash widens spreads on day 225.
Data is synthetic, so errors are measured against the hidden true price. Lower is better except for coverage.

**The actual problem: bonds that have not traded.** Every bond is quoted every fifth day, grouped by how long it has been silent.

| silent for | error, ours (bp) | error, last trade (bp) | 90% range covers | lending loss, ours | lending loss, last spread |
|---|---|---|---|---|---|
| 0-7 days | 4.4 | 4.8 | 94% | 0.29 | 0.41 |
| 8-30 days | 8.5 | 12.2 | 97% | 0.57 | 1.03 |
| over 30 days | **11.2** | 20.9 | 99% | **0.84** | 2.07 |
| never traded | **12.3** | 29.4 (rating average) | 100% | **1.16** | 5.65 |

Ranges are built to cover the next *trade*, which is noisier than the true price, so they over-cover here.

**90% range against the next trade (worst and best seed in brackets)**

| method | calm | crash, whole test | crash, from day 5 after it |
|---|---|---|---|
| raw LightGBM | 87.4% | 77.0% | 71.4% |
| conformal, frozen | 89.7% [86.0, 93.8] | 79.6% | 74.4% |
| **conformal, adjusted daily** | **90.0% [89.0, 90.6]** | **87.6%** | **91.2% [87.8, 93.8]** |

**Lending loss per 100 face** (valuing 1 point too high costs 5, too low costs 1)

| lend at | calm | crash |
|---|---|---|
| last traded price | 0.782 | 1.296 |
| last spread on today's curve | 0.365 | 0.944 |
| model median | 0.352 | 0.719 |
| raw q* quantile | **0.228** | 0.508 |
| frozen conformal q* | 0.235 | 0.503 |
| **daily-adjusted q*** (used) | 0.238 | **0.484** |

Honest reading: most of the saving comes from lending at the q* quantile instead of the median (32% lower loss). Calibration
does not lower the loss in a calm market (4% worse than the raw quantile) and helps in a crash (5% better). What it buys is
a range you can trust: for illiquid bonds, 90% ranges cover 90% of trades, against 76% for the raw model.

## Limitations
- **Synthetic data.** This shows the method works when the truth is known, not what it would earn on real Indian bonds.
- **The first days of a crash are not covered.** The daily adjustment reacts to misses, so it cannot see a jump coming. In a
  separate check, recovery took about 20-30 days when errors doubled overnight and 40 or more when they tripled.
- **Trades are random in time here.** Real trades cluster around news, so traded days may not represent quiet ones.
- **Conventions:** fixed coupons, ACT/365F, calendar-month coupon dates; no holidays, options, floating or amortising bonds.
- Same seed and machine type give a byte-identical `metrics.json`; Intel and ARM can differ in the last decimals.
