**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Vulasala Jayanth
**Institution & Roll Identifier:** IIT Delhi | 2023MT10687
**GitHub Repository Link:** https://github.com/jayanthmt1/yubi-challenge
**Target Commit Hash:** sent with the submission

## 1. Problem Definition
Many Indian corporate bonds rarely trade, yet lenders need a value today. In BSE's OTC report for 14 September–11 December 2026, 34% of 2,636 bonds had been silent for over 30 days, and 30% had at most two trades. We need a price, an honest range and a lending value.

## 2. Solution Approach with use case
A lender is offered a bond silent for 100 days.
1. They supply bonds, trades and the government curve (CSV).
2. `make value` returns a price, a 90% range and a lending value.
3. They lend against the lending value. The haircut grows with uncertainty.

**Key trade-off:** valuing too high costs more than too low. At 5:1, the best value is the 1/(1+5) = 17th percentile of the price (the newsvendor rule).

## 3. User Interface Design
Command line, CSV and one HTML page of every bond.

## 4. System Architecture & Technical Approach
Price = cash flows discounted at the government curve + credit spread. We predict the spread.
- **Features** use only trades before the valuation day: rating, sector, maturity, days silent, last spread, the issuer's other bonds and peer moves.
- **Starting point:** the bond's last spread, moved with its peers.
- **LightGBM quantile regression** predicts only the correction, because trees cannot extrapolate. In 2018 this narrowed stale-bond ranges 16%.
- **Conformal calibration** by days silent corrects the ranges. After each day, ranges widen if they missed too often and tighten if too rarely.

## 5. Invariants, Concurrency & Edge Conditions
102 tests check that:
- price falls as spread rises
- low ≤ lending value ≤ price ≤ high (at 5:1, unless held), and higher confidence is never narrower
- corrupting future trades changes no earlier result
- malformed inputs stop the run; odd trades, weak evidence and abnormal markets raise warnings
- after an odd price rise, lending ignores it until another day's trade agrees
- after issuer bad news (`events.csv`) a bond gets no value until it trades; after default, none

Ten models train in parallel; results repeat.

## 6. Empirical Benchmarks & Performance Metrics
**Real US corporate bond trades** (OSBAP/TRACE): six one-year windows, 2,000 random recently traded bonds each, last 73 days tested. Design fixed on 2018, then each window run once. Warnings came later and change no figure here.

**Indian bonds** (BSE, monthly average yields): same engine, untuned, 1,312 forecasts, October–November 2026.

| | US 2021–25 | US COVID crash | India |
|---|---|---|---|
| 90% range covers | 90.2% | 85.3% | 91.5% |
| Without daily adjustment | 87.6% | 56.2% | 90.0% |
| Error, silent over 30 days: ours / last known | 31.5 / 34.9 bp | 126 / 205 bp | 44.7 / 48.8 bp |
| Lending loss per 100, ours | 0.84 | 5.10 | 1.73 |
| Last known + same haircut | 0.92 | 5.50 | 1.82 |

**Simulated,** never-traded bonds: 12.1 bp error; rating average 42.4.

`make run` takes 15 s; pricing 400 bonds, 0.3 s.

## 7. Trade-Off Analysis & Scalability Limits
- **The model's gain is modest:** 9% lower loss than the last trade with the same haircut, more on stale bonds. Daily adjustment pulls any forecast towards 90%; a better model narrows the range.
- The first days of a crash stay uncovered. In COVID, the alert was on from 5 March 2020, the first day testable.
- **At 10× (4,000 bonds, 192,000 trades)** a run takes 2.5 s, down from 23.7 s, by solving spreads together. Training is now the bottleneck: train nightly.
- **Limits:** the haircut covers doubt about today's value, not price falls during the loan or default. The Indian test is monthly, one period. For fresh bonds, the last price is as good.

## 8. AI Assistance Audit Log
**Tool:** Claude Code (Anthropic) wrote most of the code, tests and documents, from my choice of problem and approach.

**Flaw 1, subtle design bug:** the assistant's model rebuilt spreads from rating groups and underused the bond's own last trade. Simulation hid this. On real 2018 trades it lost to the last trade on fresh bonds (13.0 against 10.3 bp). **Fix:** start from the last trade moved with its peers. Error fell to 10.3 bp and ranges narrowed 30%.

**Flaw 2, broken ordering:** the assistant adjusted range and lending value separately, untested. The results page showed a lending value below the 90% range, though the 17th percentile must exceed the 5th. It affected 25% of sample bonds. **Fix:** keep it between the 50% and 80% range limits; re-measure every loss.
