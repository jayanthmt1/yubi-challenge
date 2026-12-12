**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Vulasala Jayanth
**Institution & Roll Identifier:** IIT Delhi | 2023MT10687
**GitHub Repository Link:** https://github.com/jayanthmt1/yubi-challenge
**Target Commit Hash:** sent with the submission (a commit cannot contain its own hash)

## 1. Problem Definition
Most Indian corporate bonds trade rarely, yet lenders need a value today. The last price may be months old. We need a fair price, an honest range around it, and a number a lender can act on.

## 2. Solution Approach with use case
A lender is offered a bond that last traded 100 days ago.
1. They supply bonds, past trades and the government curve as CSV files.
2. `make value` returns a price, a 90% range and a lending value for every bond.
3. They lend against the lending value, not the price. The gap is the haircut, and it grows with uncertainty.

**Key trade-off:** valuing too high costs more than valuing too low. With a 5:1 cost ratio, the best value is the 1/(1+5) = 17th percentile of the price, not the middle (the newsvendor rule).

## 3. User Interface Design
Command line and CSV, so it fits a lender's existing batch process. A bad cell is reported by file and line.

## 4. System Architecture & Technical Approach
Price = cash flows discounted at the government curve + credit spread. The curve is observed, so we predict only the spread.
- **Features** use only trades before the valuation day: rating, sector, maturity, days silent, last spread, the issuer's other bonds, and how peers moved since.
- **LightGBM quantile regression** predicts the spread relative to its rating average. Trees cannot extrapolate, so this keeps them valid when the whole market moves. It is fast on small tabular data.
- **Conformal calibration** per liquidity tier corrects the ranges. After each day, ranges widen if they missed too often and tighten if too rarely.

## 5. Invariants, Concurrency & Edge Conditions
49 tests check that:
- price falls as spread rises, and converting price to spread and back is exact
- low ≤ price ≤ high, and higher confidence is never narrower
- corrupting future trades changes no earlier feature or range
- the same seed gives identical output
- matured, never-traded and malformed inputs are handled explicitly

The run is single-threaded by design, for reproducibility.

## 6. Empirical Benchmarks & Performance Metrics
Synthetic market with a hidden true price: 10 fresh seeds, 400 bonds, 250 days, last 50 tested. The adjustment size was tuned on separate seeds.

| | Ours | Baseline |
|---|---|---|
| Error, silent over 30 days | 11.2 bp | 20.9 bp (last trade) |
| Error, never traded | 12.3 bp | 29.4 bp (rating average) |
| 90% range coverage, calm | 90.0% | 87.4% (raw model) |
| Coverage from day 5 after a crash | 91.2% | 74.4% (frozen calibration) |
| Lending loss per 100, calm | 0.238 | 0.352 (median), 0.782 (last price) |

`make run` takes 27 s. Pricing 400 bonds takes 3 s.

## 7. Trade-Off Analysis & Scalability Limits
- **Calibration buys trust, not profit.** It raises loss 4% in calm markets and cuts it 5% in a crash. Most of the saving comes from choosing the right quantile.
- **Reaction speed against width:** faster adjustment recovers sooner but gives wider ranges. The first crash days stay uncovered.
- **At 10× (4,000 bonds, 192,000 trades)** a run takes 37 s, of which 23 s converts trade prices to spreads one at a time. Fix: store each spread when its trade arrives, then vectorise pricing.
- **Main limit:** the data is synthetic. Real trades cluster around news.

## 8. AI Assistance Audit Log
**Tool:** Claude Code (Anthropic) wrote most of the code, tests and documentation, working from my choice of problem and lending-decision approach.

**Flaw 1, wrong assumption:** the assistant wrote a test expecting ranges to recover within 10 days after errors tripled overnight. It failed, and a first "fix" that only moved the window failed again in the Docker build. **Diagnosis:** each daily step is limited, so recovery time grows with the shock. Measured over 40 runs, doubling takes about 20–30 days and tripling 40 or more. **Fix:** test a doubling over a fair window and document the limit.

**Flaw 2, missing requirement:** the first version scored only bonds that had traded and could not price outside data, so it never tested the real problem. **Fix:** CSV input, and a separate test of every bond grouped by days silent.
