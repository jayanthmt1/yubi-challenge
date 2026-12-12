# Problem 2: Illiquid Bond Valuation with a Cost-Optimal Lending Decision

[![tests](https://github.com/jayanthmt1/yubi-challenge/actions/workflows/tests.yml/badge.svg)](https://github.com/jayanthmt1/yubi-challenge/actions/workflows/tests.yml)

Prices bonds that rarely trade. For each bond it gives a **price**, a **90% range** that adjusts daily when the market
changes, and the number a lender acts on: a **lending value**, set where the cost of valuing too high balances the cost
of valuing too low.

**How common is the problem in India?** In BSE's OTC corporate bond report for 14 September to 11 December 2026, 2,636 bonds traded:

| | share of bonds |
|---|---|
| no trade for over 30 days by the end | 34% |
| at most two trades in the three months | 30% |
| share of all 110,668 trades made by the busiest 5% of bonds | 63% |

Bonds that did not trade at all are not in the report, so the true problem is larger. Source: BSE Limited,
[debt segment historical data](https://www.bseindia.com/markets/debt/debt_search); summary figures only.

## Run (one command)
```bash
make run          # Docker: build, 64 tests, simulated backtest, then price 400 sample bonds (15 s measured, 3 min allowed)
make run SEED=7   # same, on a market never used during development
make real         # backtest on real US bond trades, six separate years (about 20 s)
make value DATA=/path/to/folder   # price your own bonds
```
Without Docker (needs [uv](https://docs.astral.sh/uv/)): `make local-test`, `make local-run`, `make local-real`, `make local-value DATA=...`.
Results go to `reports/`: `report.md` (tables), `metrics.json`, `valuations.csv` (one row per bond), `real_data.md`.
**Open `reports/valuations.html`** to look up any bond: its price, 90% range and lending value on one page, with no server or internet.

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
          start from the last trade, moved with its peers ─> LightGBM predicts the correction
          ─> conformal offset by days silent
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
| `conformal.py` | calibrated ranges by days silent, and the daily adjustment |
| `decision.py` | critical fractile and the asymmetric loss |
| `engine.py`, `page.py` | the one engine behind every command; the results page |
| `pipeline.py`, `real_data.py` | simulated backtest; backtest on real trades |

## Results on real trades
1.5 million bond-days of **real US corporate bond trades** ([OSBAP](data/real/README.md), built from FINRA TRACE): 2,000 random bonds
in each of six one-year windows, tested on the last 73 days of each. The day before a bond trades, we forecast its spread, then compare with what it really traded at.
The design was fixed using 2018 only; the six periods below were then run once. Rebuild the table with `make real`.

**Five ordinary years, 2021 to 2025 (average)**

| days silent | error, ours (bp) | last trade | last trade + peers | 90% range covers | frozen range covers | lending loss, ours | lending loss, last trade |
|---|---|---|---|---|---|---|---|
| 0-7 days | **7.3** | 7.3 | 7.4 | 90.2% | 87.6% | **0.79** | 1.09 |
| 8-30 days | **17.8** | 18.9 | 19.3 | 90.6% | 88.8% | **2.16** | 3.49 |
| over 30 days | **31.5** | 34.9 | 37.4 | 91.5% | 90.7% | **3.63** | 7.18 |
| all | **7.7** | 7.8 | 7.9 | 90.2% | 87.6% | **0.84** | 1.19 |

**COVID crash, test period March to May 2020**

| days silent | error, ours (bp) | last trade | last trade + peers | 90% range covers | frozen range covers | lending loss, ours | lending loss, last trade |
|---|---|---|---|---|---|---|---|
| 0-7 days | **47.1** | 47.6 | 47.2 | 85.5% | 56.7% | **4.78** | 6.08 |
| 8-30 days | **89.0** | 112.7 | 90.9 | 80.5% | 44.7% | **11.47** | 23.32 |
| over 30 days | **126.2** | 204.9 | 128.3 | 78.5% | 44.4% | **16.86** | 48.86 |
| all | **49.1** | 50.9 | 49.3 | 85.3% | 56.2% | **5.10** | 6.98 |

- **The range holds on real data:** 90% ranges covered between 89.7% and 90.7% of trades in every ordinary year. In the COVID
  crash they covered 85%, against 56% without the daily adjustment.
- **The price helps when the last trade is old.** For bonds silent over 30 days we beat the last trade in all six periods. For a bond
  that traded this week, the last trade is already as good as our estimate.
- **Most of the COVID gain comes from moving the last trade with its peers;** the model adds a little on top.
- Lending loss is per 100 face, when valuing 1 point too high costs 5 and 1 point too low costs 1.

This US source has no ratings or coupons, so bonds are grouped by their
earlier spread level, and errors are in spread rather than price.

## Results on Indian bonds
BSE's export gives one row per bond for the period chosen, not daily history. So we downloaded 12 calendar months by hand (December 2025
to November 2026) and asked the same engine, with no tuning, to forecast each bond's average yield for the next month it trades. The
test covers October and November 2026: 1,312 forecasts on 841 bonds, run on a design fixed beforehand.

| since the bond's previous monthly row | forecasts | error, ours (bp) | error, last known yield | 90% range covers | lending loss, ours | lending loss, last yield |
|---|---|---|---|---|---|---|
| 8-30 days | 554 | 38.0 | 38.7 | 91.3% | 1.60 | 2.05 |
| over 30 days | 730 | **44.7** | 48.8 | 91.8% | **1.82** | 3.58 |
| all | 1,312 | **41.6** | 44.1 | **91.5%** | **1.73** | 2.90 |

- **The range holds in India too.** Resampling bonds puts coverage between 90% and 93%.
- **The yield forecast is modestly better** (6%) on average; the typical (median) error is the same as using the last yield.
- **Limits:** one test period, monthly averages instead of single trades, and no ratings or sectors in the file. Ranges are wide, about
  2 percentage points on a typical 9.2% yield, because many of these are small, risky issuers.

BSE's terms bar automated collection and its files may not be republished, so none are included. With your own downloads:
`PYTHONPATH=src uv run --frozen python scripts/bse_monthly.py FOLDER` (instructions in [the script](scripts/bse_monthly.py)).
Source: BSE Limited; summary figures only.

## Results on simulated markets
Simulation adds what real data cannot: a known true price, and bonds that never trade. Average of 10 fresh seeds (301-310), each
with 400 bonds and 250 days, tested on the last 50. In the crash version, spreads jump on day 225.

**Every bond quoted every fifth day, scored against the hidden true price (calm market)**

| silent for | error, ours (bp) | error, last trade (bp) | lending loss, ours | lending loss, last spread |
|---|---|---|---|---|
| 0-7 days | 4.5 | 4.8 | 0.26 | 0.42 |
| 8-30 days | 9.1 | 11.4 | 0.52 | 1.07 |
| over 30 days | **12.9** | 22.6 | **0.86** | 2.30 |
| never traded | **12.1** | 42.4 (rating average) | **0.96** | 8.81 |

**90% range against the next trade (worst and best seed in brackets)**

| method | calm | crash, whole test | crash, from day 5 after it |
|---|---|---|---|
| raw LightGBM | 84.7% | 71.0% | 62.7% |
| conformal, frozen | 89.7% | 76.6% | 69.4% |
| **conformal, adjusted daily** | **89.9% [89.3, 90.5]** | **87.3%** | **91.8% [87.9, 93.9]** |

**Lending loss per 100 face**

| lend at | calm | crash |
|---|---|---|
| last traded price | 0.872 | 1.463 |
| last spread on today's curve | 0.395 | 1.033 |
| model median | 0.328 | 0.704 |
| raw q* quantile | **0.207** | 0.520 |
| frozen conformal q* | 0.209 | 0.512 |
| **daily-adjusted q*** (used) | 0.213 | **0.478** |

Honest reading: most of the saving comes from lending at the q* quantile instead of the median (35% lower loss). Calibration does not
lower the loss in a calm market (3% worse than the raw quantile) and helps in a crash (8% better). What it buys is a range you can trust.

## Speed
| 4,000 bonds, 192,000 trades, laptop | before | now |
|---|---|---|
| read trades and turn prices into spreads | 15.3 s | 0.6 s |
| train, calibrate and price every bond | 8.4 s | 1.9 s |
| total | 23.7 s | **2.5 s** |

Spreads are now solved for all trades at once (Newton's method on arrays) and the ten independent models train side by side. The old
one-bond-at-a-time pricer is kept as the reference: tests check that both agree. 400 bonds take 0.3 s.

## Limitations
- **One correction after the tests.** The lending value could fall below the bottom of the 90% range (25% of sample bonds, about 1% of real
  trades), because the two are adjusted separately. It is now kept in order with the ranges, and every lending loss above was measured
  again. Prices, ranges and coverage did not change.
- **The daily test uses US trades;** the Indian test is monthly and covers one period. Both forecast spreads or yields, not full prices.
- **A forecast is scored only when a bond trades.** If bonds trade because of news, quiet days may behave differently.
- **The first days of a crash are not covered.** The daily adjustment reacts to misses, so it cannot see a jump coming. In a separate
  check, recovery took about 20-30 days when errors doubled overnight and 40 or more when they tripled.
- **Coverage is calibrated by days silent, not by liquidity tier.** In simulation the illiquid tier as a whole gets 84%, not 90%.
- **Conventions:** fixed coupons, ACT/365F, calendar-month coupon dates; no holidays, options, floating or amortising bonds.
- Same seed and machine type give a byte-identical `metrics.json`; Intel and ARM can differ in the last decimals.
