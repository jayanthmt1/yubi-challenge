**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Vulasala Jayanth
**Institution & Roll Identifier:** IIT Delhi | 2023MT10687
**GitHub Repository Link:** https://github.com/jayanthmt1/yubi-challenge
**Target Commit Hash:** sent with the submission (a commit cannot contain its own hash)

## 1. Problem Definition
Most Indian corporate bonds trade rarely, yet lenders need a value today. The last price may be months old. We need a fair price, an honest range, and a number a lender can act on.

## 2. Solution Approach with use case
A lender is offered a bond that last traded 100 days ago.
1. They supply bonds, past trades and the government curve as CSV files.
2. `make value` returns a price, a 90% range and a lending value for every bond.
3. They lend against the lending value, not the price. The gap is the haircut, and it grows with uncertainty.

**Key trade-off:** valuing too high costs more than valuing too low. With a 5:1 cost ratio, the best value is the 1/(1+5) = 17th percentile of the price, not the middle (the newsvendor rule).

## 3. User Interface Design
Command line and CSV, to fit a lender's batch process. Bad cells are reported by file and line.

## 4. System Architecture & Technical Approach
Price = cash flows discounted at the government curve + credit spread. The curve is observed, so we predict only the spread.
- **Features** use only trades before the valuation day: rating, sector, maturity, days silent, last spread, the issuer's other bonds, and how peers moved since.
- **Starting point:** the bond's last spread, moved by as much as its peers have moved since.
- **LightGBM quantile regression** predicts only the correction to that. Trees cannot extrapolate, so this keeps them valid when the market moves.
- **Conformal calibration** by days silent corrects the ranges. After each day, ranges widen if they missed too often and tighten if too rarely.

## 5. Invariants, Concurrency & Edge Conditions
53 tests check that:
- price falls as spread rises, and converting price to spread and back is exact
- low ≤ price ≤ high, and higher confidence is never narrower
- corrupting future trades changes no earlier feature or range
- the same seed gives identical output
- matured, never-traded and malformed inputs are handled explicitly

The run is single-threaded by design, for reproducibility.

## 6. Empirical Benchmarks & Performance Metrics
**Real US corporate bond trades** (OSBAP/TRACE): six one-year windows, 2,000 random bonds each, tested on the last 73 days. I found no complete, free Indian set. Design fixed on 2018, then each window run once.

| | 2021–2025 | COVID crash |
|---|---|---|
| 90% range covers | 90.2% | 85.3% |
| Same, without daily adjustment | 87.6% | 56.2% |
| Error, silent over 30 days: ours / last trade | 31.5 / 34.9 bp | 126 / 205 bp |
| Lending loss per 100, all bonds: ours / last trade | 0.86 / 1.19 | 5.09 / 6.98 |

**Simulated** (10 fresh seeds, hidden true price): never-traded bonds, error 12.1 bp against 42.4 bp for the rating average.

`make run` takes about 30 s, `make real` about a minute.

## 7. Trade-Off Analysis & Scalability Limits
- **Calibration buys trust, not profit.** In simulation it raises loss 5% in calm markets and cuts it 7% in a crash. Most of the saving comes from choosing the right quantile.
- **Speed against width:** faster adjustment recovers sooner but widens ranges. The first crash days stay uncovered.
- **At 10× (4,000 bonds, 192,000 trades)** a run takes 37 s, of which 23 s converts trade prices to spreads one at a time. Fix: store each spread when its trade arrives, then vectorise pricing.
- **Limits:** tested on US trades, not Indian. For a bond that traded this week, the last price is already as good as ours.

## 8. AI Assistance Audit Log
**Tool:** Claude Code (Anthropic) wrote most of the code, tests and documentation, working from my choice of problem and lending-decision approach.

**Flaw 1, subtle design bug:** the assistant's model rebuilt each spread from its rating group and underused the bond's own last trade. Simulation hid this. On real 2018 trades it lost to the last trade for recently traded bonds (13.0 against 10.3 bp). **Fix:** start from the last trade moved with its peers and predict only the correction. Error fell to 10.3 bp and ranges became 30% narrower.

**Flaw 2, wrong assumption:** a test expected ranges to recover within 10 days after errors tripled. It failed. **Diagnosis:** daily steps are limited, so recovery grows with the shock: 20–30 days for a doubling, 40 or more for a tripling. **Fix:** test a doubling and document the limit.
