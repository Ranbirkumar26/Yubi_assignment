# Problem 1: High-Precision Bond Pricing Engine

**Candidate Name:** Ranbir Kumar
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BAI1119
**GitHub Repository Link:** https://github.com/Ranbirkumar26/Yubi_assignment
**Target Commit Hash:** 8e9f798 (implementation; the final submitted SHA is in the submission message, since a commit cannot contain its own hash)

## 1. Problem Definition
Price a heterogeneous book deterministically and fast: term-sheet conventions (day count, stubs, end-of-month, business-day rolls, step-up, amortisation, calls), clean/dirty/accrued, yield both ways, risk, curve valuation, and RFQ demand elasticity.

## 2. Solution Approach with usecase
1. A desk loads term sheets (JSON), quotes and curve quotes (CSV).
2. Term sheets are validated, then expanded into a cached schedule.
3. `make run` prices the book: yield, yield-to-worst, duration, convexity, DV01, Z-spread; bad rows get a per-bond error, never aborting the batch.
4. RFQ history gives an elasticity estimate with 95% CI and a revenue-optimal markup, reported only if demand is significantly elastic.

Trade-offs: float64 numpy for throughput, Decimal only to round published numbers; safeguarded Newton (convergence on deep discounts); street periodic-compounding yield.

## 3. User Interface Design
CLI plus CSV/JSON files; no GUI, the consumer is a pipeline.

## 4. System Architecture & Technical Approach
Price: P = sum_j CF_j (1 + y/f)^-(w+j), with w = f x accrual fraction from settlement to the next coupon (below 1 in a short stub, above 1 in a long stub). ACT/ACT ICMA is computed by overlap with the regular coupon grid, handling stubs and accrued uniformly. Derivatives are analytic (duration, convexity, DV01, d ln P / d ln y).

Callables become extra redemption scenarios (rows), so yield-to-worst is a min over rows. Rows are sorted by width and padded in 4096-row chunks; the kernel accumulates column by column over exact-zero padding, so a bond's result is bitwise independent of its batch. Curve: par-quote bootstrap, log-linear discount factors. Demand: ln Q = a + e ln(P/mid), HC1 errors, optimum m* = -1/(1+e).

## 5. Invariants, Concurrency & Edge Conditions
Invariants (69 tests; hypothesis properties over random bonds, day counts, frequencies, stubs, calendars):
- price(yield(P)) = P to 1e-9; price strictly decreasing in yield; convexity positive; dirty = clean + accrued.
- Independent re-discounting matches (1e-11); analytic DV01 matches finite difference.
- ICMA bond at yield = coupon on a coupon date prices at 100.
- Price-to-worst never exceeds price-to-maturity; YTW is the scenario minimum.
- Amortisation sums to face; zero-coupon and annuity closed forms match.
- Bitwise identical results across batch compositions and repeats.

Edge cases tested: settlement at/after maturity or before issue, unattainable prices, negative yields, 100-year monthly bonds, Feb-29 and weekend/holiday maturities, NaN/inf, unsorted or duplicate steps, amortisation or calls off the grid, insignificant elasticity.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Apple arm64 laptop, macOS, Python 3.12.13, numpy 2.2.6, one process. Data: seeded synthetic books (fixed, zero, step-up, amortising, callable; seven day counts).
- Batch: 20,000 price-to-yield solves with risk (600 distinct term sheets, warm schedule cache): about 51k bonds/s, 15x a pure-Python bisection baseline (3.3k/s).
- Single call: p50 0.47 ms, p95 3.1 ms, p99 6.3 ms; cold schedule build p50 75 us.
- Out-of-sample yield recovery (fresh seeds, 2,000 bonds each, 0 failures): max error 1.9e-12 and 1.5e-10.
- Elasticity on 2,000 synthetic RFQs: estimate -148.9 (95% CI -155.8 to -142.0) against true -150.

Caveat: prices are synthetic; this shows internal consistency, not agreement with an external library.

## 7. Trade-Off Analysis & Scalability Limits
- Bitwise determinism needs a Python loop over cash-flow columns, which inflates single-call latency for long monthly bonds (the p99 tail) but proves batch independence.
- At 10x scale the bottlenecks are Python scenario construction and the column loop. Remediation: cache per-schedule cash-flow arrays and shift only w per settlement, a ragged layout, a compiled kernel (numba or Rust), and process sharding (rows are independent).
- Not modelled: ex-coupon periods, floaters, movable holidays, option-adjusted valuation.

## 8. AI Assistance Audit Log
Tools: Claude Code (Claude Opus 5.5) for code and tests; all output verified by running the suite.

Flaws found:
1. Elasticity: the first design reported m* = -1/(1+e) whenever e < -1. A test with true e = -0.5 gave e = -2.09, CI [-4.8, 0.6]: a spurious 92% markup. Diagnosis: about 80 bp of price variation cannot identify e under noise. Fix: report the optimum only when the CI upper bound is below -1.
2. Scenario builder: the first draft double-scaled cash flows and normalised accrued with a self-cancelling expression. Caught on re-read, then confirmed by the annuity closed form. Fix: one explicit rebase by outstanding balance; call redemption applies to the balance after scheduled amortisation.
3. A 30/360 US test expected 183/360 for 28 Feb to 31 Aug; the convention gives 180/360 (month-end February makes d1 = 30). The test was wrong, not the code.
