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
make run          # Docker: build, 107 tests, simulated backtest, then price 400 sample bonds (15 s once the base images are downloaded; 3 min allowed)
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
| `trades.csv` | `date, bond_id, clean_price` (per 100 face); optional `size_cr` |
| `curve.csv` | `date, b0, b1, b2, tau` (Nelson-Siegel, continuous compounding) |
| `events.csv` (optional) | `issuer_id, date, event`: bad news about an issuer, `DOWNGRADE`, `DISTRESS` or `DEFAULT` |

- Dates are `YYYY-MM-DD`; `coupon` is a fraction (0.085 = 8.5%); `frequency` is 1, 2 or 4.
- `rating`: AAA, AA, A or BBB, with or without `+` or `-` (AA+ is compared with the AA group). `sector`: FIN, NBFC, INFRA, PSU, MFG; anything
  else counts as "other". `liquidity_tier`: liquid, medium, illiquid.
- The last curve date is the valuation date. Only trades **before** it are used. Missing curve days carry the last curve.
- **The files must already be consistent, because the tool can rarely tell if they are not.** Use clean prices (no accrued interest), per 100 of face value,
  in one currency. One sample bond with accrued interest included in all its prices came out at 105.09 instead of 99.02, with no warning. Leave out callable,
  puttable, floating-rate and amortising bonds. Give a restructured bond a new `bond_id`, so old prices are not read under new terms.
- A bad cell stops the run and names its file and line. Fewer than 200 training or 30 calibration trades is an error.
- A last trade far from what was expected the day before gets the warning `CHECK_LAST_TRADE`. It ends in `_ISSUER_MOVED` if the
  issuer's other bonds moved the same way (so it may be real news), `_ISSUER_CALM` if they did not (it may be a typo or a forced sale), or nothing
  if none of them traded. In 2021-2025, 177 real trades were this odd: at the next trade 37% had kept the move and 34% had bounced back. With a calm
  issuer 62% bounced back (50 trades), with moving ones 25% (28). In COVID the clue hardly helped. It never changes a price: following the odd
  trade gave a smaller next error than ignoring it (median 36 bp against 45).
- `trades.csv` may have an optional `size_cr` (trade size). If the odd trade was under half the bond's usual daily volume, the warning ends in
  `_SMALL_SIZE`. In 2021-2025 such small odd trades bounced back 57% of the time (77 trades), usual or large ones 17% (100); in COVID 35% against 16%.
- After an odd price **rise** the lending value ignores that trade, as if the bond had stayed silent, until it trades normally on a later day
  (`lending_held`). On 67 such real trades in 2021-2025 this cut the lending loss per 100 from 12.9 to 4.0, and in COVID (101 trades) from 46.7 to 29.8,
  measured at the bond's next trade. A held value may sit below the 90% range. The results tables below do not include this. Any later trade near the
  new price ends the hold, so the same mistake repeated on two days gets through. Rerun all of this: `scripts/odd_trades.py`.
- An odd rise can also lift other bonds through their rating group or issuer. Every lending value that this moves by 5 bp or more ignores that trade
  too, with the warning `PEERS_ROSE` or, for a never-traded bond of that issuer, `ISSUER_ROSE`.
- `RATING_LEVEL_UNRELIABLE`: no value for a whole rating group when its level rests on at most 3 bonds and one of them has an odd last trade. Without
  this, one typo in a quiet group raised the lending value of 77 other sample bonds by about 9 points.
- An odd rise of about the accrued interest is named `CHECK_LAST_TRADE_LOOKS_DIRTY` (interest probably included). In simulation, one such entry was named or
  stopped for 33 of 33 liquid bonds, 20 of 27 medium and 7 of 36 illiquid ones, with 1 false label in 4,800 bonds.
- `ISSUER_FELL` marks bonds that have not traded since another bond of their issuer fell oddly in the last 30 days. Their price may not show it yet.
- **Issuer news (`events.csv`).** After a downgrade or distress signal, a bond gets no value (`NEWS_SINCE_LAST_TRADE`) until it trades on a later day,
  because its price would come from before the news. After a default no bond of the issuer is valued (`ISSUER_DEFAULT`), even if it trades: what each
  is worth depends on its seniority and security, which the tool does not know, and one shared number would be wrong. Its later trades are ignored.
- Every price has an `evidence` grade for what it was compared with. `STRONG`: the bond traded in the last 30 days. `FAIR`: silent 31-120 days, or
  never traded but at least 2 other bonds of its issuer have in the last 120 days. `WEAK`: silent longer, or never traded with no such bonds, or fewer than 3 other bonds of its rating
  traded in the last 5 days. `WEAK` means ask a person before lending. In thin simulated markets not used to set the rule, 90% ranges covered
  90-95% for `STRONG` and `FAIR` and 87-91% for `WEAK`. It is a label and never changes a price.
  While the market alert below is on, every bond is `WEAK`: bonds then move together, so many comparables are not many independent clues. On real trades,
  the errors of 100 bonds in one risk group on one day carry about as much information as 6 independent ones. On COVID alert days 90% ranges covered
  65% even for `STRONG` bonds, against 94% on the other COVID days.
- **Market alert:** if more than 25% of trades in the last 3 trading days fell outside their 90% range (normal is 10%), the command and the page
  say so. In the COVID window it was on from 5 March 2020, the first day it could be judged, so how fast it catches the start of a crash
  is untested. In 2021-2025 it was on for 5 of 242 days. It needs 50 trades in those 3 days; with fewer it says it is unavailable.
- **Trade data alert:** if the newest trade is over a week old, or the last week has under a quarter of the usual trades (when 20 or more are usual), the command and the page say
  so and every bond is `WEAK`. A broken feed would otherwise look like a calm market. It never fired on 1,776 real market days.
- **Government curve alert:** the same curve for 5 days or more means it stopped updating, so rate moves would look like credit news. Every bond is `WEAK`.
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
1.5 million bond-days of **real US corporate bond trades** ([OSBAP](data/real/README.md), built from FINRA TRACE): 2,000 bonds
in each of six one-year windows, drawn at random from those that traded at least twice in the 120 days before (and were not distressed), tested on the last 73 days of each. The day before a bond trades, we forecast its spread, then compare with what it really traded at.
The design was fixed using 2018 only; the six periods below were then run once. The warnings, alerts and holds were added
later, looking at the same periods, and change no figure in these tables. Rebuild them with `make real`; its final table averages all six windows, COVID included.

**Five ordinary years, 2021 to 2025 (average)**

| days silent | trades scored | error, ours (bp) | last trade | last trade + peers | 90% range covers | frozen range covers | lending loss, ours | last trade + same haircut | last trade, no haircut |
|---|---|---|---|---|---|---|---|---|---|
| 0-7 days | 238,698 | **7.3** | 7.3 | 7.4 | 90.2% | 87.6% | **0.79** | 0.85 | 1.09 |
| 8-30 days | 6,464 | **17.8** | 18.9 | 19.3 | 90.6% | 88.8% | **2.16** | 2.78 | 3.49 |
| over 30 days | 1,205 | **31.5** | 34.9 | 37.4 | 91.5% | 90.7% | **3.63** | 4.11 | 7.18 |
| all | 246,367 | **7.7** | 7.8 | 7.9 | 90.2% | 87.6% | **0.84** | 0.92 | 1.19 |

**COVID crash, test period March to May 2020**

| days silent | trades scored | error, ours (bp) | last trade | last trade + peers | 90% range covers | frozen range covers | lending loss, ours | last trade + same haircut | last trade, no haircut |
|---|---|---|---|---|---|---|---|---|---|
| 0-7 days | 42,726 | **47.1** | 47.6 | 47.2 | 85.5% | 56.7% | **4.78** | 4.99 | 6.08 |
| 8-30 days | 1,603 | **89.0** | 112.7 | 90.9 | 80.5% | 44.7% | **11.47** | 15.85 | 23.32 |
| over 30 days | 293 | **126.2** | 204.9 | 128.3 | 78.5% | 44.4% | **16.86** | 22.79 | 48.86 |
| all | 44,622 | **49.1** | 50.9 | 49.3 | 85.3% | 56.2% | **5.10** | 5.50 | 6.98 |

- **The range holds on real data:** 90% ranges covered between 89.7% and 90.7% of trades in every ordinary year. In the COVID
  crash they covered 85%, against 56% without the daily adjustment.
- **The price helps when the last trade is old.** For bonds silent over 30 days we beat the last trade in all six periods. For a bond
  that traded this week, the last trade is already as good as our estimate.
- **Most of the COVID gain comes from moving the last trade with its peers;** the model adds a little on top.
- **What lowers the lending loss:** mostly the haircut itself. Against the last trade with the same kind of calibrated haircut, ours is 9%
  lower in ordinary years and 7% lower in the crash; for bonds silent over 30 days, 12% and 26%.
- **What the model adds:** the daily adjustment would pull coverage towards 90% for almost any forecast. A better model gives a *narrower*
  range: see [Why LightGBM](#why-lightgbm).
- Lending loss is per 100 face, when valuing 1 point too high costs 5 and 1 point too low costs 1.

This US source has no ratings or coupons, so bonds are grouped by their
earlier spread level, and errors are in spread rather than price.

## Results on Indian bonds
BSE's export gives one row per bond for the period chosen, not daily history. So we downloaded 12 calendar months by hand (December 2025
to November 2026) and asked the same engine, with no tuning, to forecast each bond's average yield for the next month it trades. The
test covers October and November 2026: 1,312 forecasts on 841 bonds, run on a design fixed beforehand.

| since the bond's previous monthly row | forecasts | error, ours (bp) | error, last known yield | 90% range covers | lending loss, ours | last yield + same haircut | last yield, no haircut |
|---|---|---|---|---|---|---|---|
| 8-30 days | 554 | 38.0 | 38.7 | 91.3% | 1.60 | 1.59 | 2.05 |
| over 30 days | 730 | **44.7** | 48.8 | 91.8% | **1.82** | 2.00 | 3.58 |
| all | 1,312 | **41.6** | 44.1 | **91.5%** | **1.73** | 1.82 | 2.90 |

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

## Why LightGBM
Four approaches with the same inputs and calibration, compared on 2018 only, the year used for development:

| | error, silent over 30 days (bp) | 90% range width, same bonds (bp) | lending loss, all bonds |
|---|---|---|---|
| no model: last trade moved with its peers | 34.4 | 132 | 1.32 |
| linear quantile regression | 33.6 | 126 | 1.25 |
| **LightGBM** (used) | **32.5** | **111** | **1.21** |
| scikit-learn gradient boosting | 32.2 | 108 | 1.20 |

Boosted trees help most where it matters, on stale bonds. The two versions tie, and LightGBM trains faster. For fresh bonds all four are
within 0.3 bp, so better data (ratings, trade size) should help more than a bigger model.

## Speed
| 4,000 bonds, 192,000 trades, Apple M4 with 10 cores | before | now |
|---|---|---|
| read trades and turn prices into spreads | 15.3 s | 0.6 s |
| train, calibrate and price every bond | 8.4 s | 1.9 s |
| total | 23.7 s | **2.5 s** |

Spreads are now solved for all trades at once (Newton's method on arrays) and the ten independent models train side by side. The old
one-bond-at-a-time pricer is kept as the reference: tests check that both agree. 400 bonds take 0.3 s. With a single training thread,
4,000 bonds take about 9 s. 20,000 bonds take 13 s and about 2 GB of memory.

## What you can rebuild
`make run` rebuilds seed 42, `make real` the real-trade tables, and `scripts/ten_seeds.py` the simulated averages. Two things cannot be rebuilt from this
repository: the Indian table (BSE does not allow republishing its files) and the 2018 development results, whose data is not included.

## Limitations
- **The haircut covers valuation doubt only:** how wrong today's value may be, up to the next trade. It does not cover price falls during the
  loan or default, so it is the first layer of a real haircut, not the whole. The 5:1 cost ratio is an example for the lender to set.
  For comparison, RBI's [repo directions, 2025](https://www.rbi.org.in/SCRIPTs/BS_ViewMasDirections.aspx?id=12920) (para 12) set a minimum haircut of 2% on
  listed corporate bonds and allow more for tenor and illiquidity. This tool measures part of that "more"; it does not replace the minimum.
- **One correction after the tests.** The lending value could fall below the bottom of the 90% range (25% of sample bonds, about 1% of real
  trades), because the two are adjusted separately. It is now kept in order with the ranges, and every lending loss above was measured
  again. Prices, ranges and coverage did not change.
- **A wrong but believable last price misleads us.** Our price follows a bond's last trade closely: if that trade is 3% off, so are we, and the
  range does not show it. The warning catches a 3% error on all liquid bonds tested and 86% of medium ones, but only 5% of illiquid ones, where
  there is little to compare with. Impossible prices stop the run instead.
- **Sudden trouble at an issuer.** The tool reads trades only: it does not watch the news. Someone must enter it in `events.csv`. If nobody does, it cannot know.
  If one falls, its silent bonds are flagged but their prices hardly move, so a person must decide.
  Changing the rating in `bonds.csv` after a downgrade does not help: on 45 sample bonds moved from AA to BBB the price changed by 0.01 (median),
  because each price starts from the bond's own last trade. Enter a `DOWNGRADE` event instead. The tool withholds a value; it does not estimate the size of a
  credit loss or a recovery. That needs default and recovery data by seniority, which we did not have.
- **Someone can push a price up on purpose.** Two trades on two days, each about 2% higher, raised one quiet sample bond's lending value from 93.34 to 97.05,
  graded `STRONG`, with no warning. A lender should check who traded, and how much.
- **A wrong rise too small to be flagged gets through**, and in a quiet rating group it can lift other bonds too. In 404 random extreme markets with one
  added price rise, flagged rises no longer moved another bond's lending value by more than 2.9 points without a warning (8 markets over 1 point).
  Unflagged ones moved at least one lending value by more than 1 point in 86 markets, by far more in crashes or with few trades. Check trades at the source.
- **Trade size only adds a warning.** In 2021-2025, ignoring a small odd trade would have predicted the next one better (19 against 46 bp). The price still
  follows it, because the model was frozen before we found this.
- **Very long silence.** On real US trades in 2021-2025, ranges covered 91% for bonds silent 61-120 days (313 trades) but 84% beyond 120 days
  (131 trades): too confident there.
- **Where there is almost nothing to compare with, ranges are too narrow.** In simulation, when one rating group almost never trades, its 90%
  ranges cover only 74-83%. For never-traded bonds of unknown companies in a very uneven market with a tenth of the trades, 78%.
- **The daily test uses US trades;** the Indian test is monthly and covers one period. Both forecast spreads or yields, not full prices.
- **A forecast is scored only when a bond trades.** If bonds trade because of news, quiet days may behave differently.
- **The first days of a crash are not covered.** The daily adjustment reacts to misses, so it cannot see a jump coming, and the market alert confirms trouble rather than predicting it. In a separate
  check, recovery took about 20-30 days when errors doubled overnight and 40 or more when they tripled.
- **Coverage is calibrated by days silent, not by liquidity tier.** In simulation the illiquid tier as a whole gets 84%, not 90%.
- **Conventions:** fixed coupons, ACT/365F, calendar-month coupon dates, a full first coupon; no holidays, options, floating or amortising bonds.
- Same seed and machine type give a byte-identical `metrics.json`; Intel and ARM can differ in the last decimals.
