**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Vulasala Jayanth
**Institution & Roll Identifier:** IIT Delhi | 2023MT10687
**GitHub Repository Link:** https://github.com/jayanthmt1/yubi-challenge
**Target Commit Hash:** sent with the submission

## 1. Problem Definition
Many Indian corporate bonds rarely trade, yet lenders need a value today. In BSE's OTC report for 14 September–11 December 2026, 34% of 2,636 bonds had been silent for over 30 days, and 30% had at most two trades. We need a fair price, an honest range, and a lending value.

## 2. Solution Approach with use case
A lender is offered a bond that last traded 100 days ago.
1. They supply bonds, trades and the government curve as CSVs.
2. `make value` returns a price, a 90% range and a lending value for every bond.
3. They lend against the lending value. Its gap to the price, the haircut, grows with uncertainty.

**Key trade-off:** valuing too high costs more than too low. At 5:1, the best value is the 1/(1+5) = 17th percentile of the price (the newsvendor rule).

## 3. User Interface Design
Command line and CSV for batch use, plus one HTML page: pick a bond, see its price, range and lending value.

## 4. System Architecture & Technical Approach
Price = cash flows discounted at the government curve + credit spread. The curve is observed, so we predict the spread.
- **Features** use only trades before the valuation day: rating, sector, maturity, days silent, last spread, the issuer's other bonds and peer moves.
- **Starting point:** the bond's last spread, moved as its peers moved since.
- **LightGBM quantile regression** predicts only the correction, because trees cannot extrapolate when markets move.
- **Conformal calibration** by days silent corrects the ranges. After each day, ranges widen if they missed too often and tighten if too rarely.

## 5. Invariants, Concurrency & Edge Conditions
64 tests check that:
- price falls as spread rises, and converts to spread and back exactly
- low ≤ lending value ≤ price ≤ high, and higher confidence is never narrower
- the fast pricer matches a one-bond-at-a-time reference
- corrupting future trades changes no earlier feature or range
- the same seed gives identical output
- matured, never-traded and malformed inputs are handled

Ten models train in parallel, each single-threaded, so results repeat exactly.

## 6. Empirical Benchmarks & Performance Metrics
**Real US corporate bond trades** (OSBAP/TRACE): six one-year windows, 2,000 random bonds each, tested on the last 73 days. Design fixed on 2018, then each window run once (losses re-measured after Flaw 2).

**Indian bonds** (BSE, monthly average yields, hand-downloaded): same engine, untuned, 1,312 forecasts, October–November 2026.

| | US 2021–25 | US COVID crash | India |
|---|---|---|---|
| 90% range covers | 90.2% | 85.3% | 91.5% |
| Without daily adjustment | 87.6% | 56.2% | 90.0% |
| Error, silent over 30 days: ours / last known | 31.5 / 34.9 bp | 126 / 205 bp | 44.7 / 48.8 bp |
| Lending loss per 100: ours / last known | 0.84 / 1.19 | 5.10 / 6.98 | 1.73 / 2.90 |

**Simulated,** never-traded bonds: error 12.1 bp; rating average 42.4 bp.

`make run` takes 15 s; pricing 400 bonds, 0.3 s.

## 7. Trade-Off Analysis & Scalability Limits
- **Calibration buys trust, not profit.** In simulation it raises loss 3% in calm markets and cuts it 8% in a crash. Most of the saving comes from the quantile choice.
- Faster adjustment widens ranges. The first crash days stay uncovered.
- **At 10× (4,000 bonds, 192,000 trades)** a run takes 2.5 s, down from 23.7 s, by solving all spreads at once. Training is now the bottleneck. Fix: train nightly, price on demand.
- **Limits:** the Indian test is monthly and covers one period. For a bond that traded this week, the last price is as good as ours.

## 8. AI Assistance Audit Log
**Tool:** Claude Code (Anthropic) wrote most of the code, tests and documentation, from my choice of problem and approach.

**Flaw 1, subtle design bug:** the assistant's model rebuilt spreads from rating groups and underused the bond's own last trade. Simulation hid this. On real 2018 trades it lost to the last trade for recently traded bonds (13.0 against 10.3 bp). **Fix:** start from the last trade moved with its peers. Error fell to 10.3 bp and ranges narrowed 30%.

**Flaw 2, broken ordering:** the assistant adjusted range and lending value separately, and no test compared them. The results page showed a lending value below the 90% range, though the 17th percentile must exceed the 5th. It affected 25% of sample bonds. **Fix:** keep it between the 50% and 80% range limits, test it, re-measure every loss.
