# Problem 1: High-Precision Bond Pricing Engine

**Candidate Name:** Ranbir Kumar
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BAI1119
**GitHub Repository Link:** https://github.com/Ranbirkumar26/Yubi_assignment
**Target Commit Hash:** 631dbb2 (last code change, CI green; later commits only touch documentation, since a commit cannot contain its own hash)

## 1. Problem Definition
Price a heterogeneous book deterministically and fast: fixed, zero, step-up, amortising, callable, putable, floating-rate and inflation-linked bonds, with exact conventions, yield both ways, risk, curve valuation and RFQ demand elasticity.

## 2. Solution Approach with usecase
A desk loads term sheets, quotes and curves, then prices the book through the CLI, or through the API and dashboard. Bad rows return a per-bond error and never abort the batch. RFQ history yields an elasticity estimate and an expected-profit-maximising markup, quoted only when the demand slope is reliably negative.

## 3. User Interface Design
CLI for pipelines. FastAPI service with OpenAPI docs and Prometheus metrics. React dashboard (book, bond detail with price-yield curve, curves, key-rate durations, elasticity fit), served by the same container.

## 4. System Architecture & Technical Approach
Price is sum CF_j (1 + y/f)^-(w + j), with stub fraction w. Callable and putable bonds expand into one row per redemption scenario, so yield-to-worst is a minimum over rows. Rows are stored CSR, solved by a safeguarded Newton in a Rust kernel (rayon across rows, sequential sum within a row) with a numpy fallback. Schedules and cash plans are cached. OAS uses a Hull-White trinomial lattice calibrated to the curve. FRN caps and floors use Bachelier; inflation bonds use a lagged, interpolated CPI index ratio.

## 5. Invariants, Concurrency & Edge Conditions
272 tests. Properties over random bonds: price(yield(P)) = P to 1e-9; price strictly decreasing in yield; dirty = clean + accrued; amortisation sums to face; price-to-worst never above price-to-maturity; callable <= straight <= putable; the lattice reprices discount bonds to 1e-12; key-rate durations sum to effective duration; bitwise identical results across batch composition and thread count; Rust and numpy agree to 1e-12; parallel API requests equal sequential ones. Edge cases: settlement at or after maturity, unattainable prices, negative yields, Feb-29 and holiday maturities, missing CPI, calendar coverage gaps (raise, never assume no holidays).

## 6. Empirical Benchmarks & Performance Metrics
Apple arm64, 8 CPUs, Python 3.12, median of 7 runs. 1M-bond book: 99.5k bonds/s on Rust, 84.9k on numpy, against 3.4k for a naive Python bisection (about 29x). At 1k bonds Rust is 3.9x numpy. Single call p50: 26 us (Rust), 485 us (numpy). External accuracy: all 726 Treasury auctions reprice to published yield within 4e-7 percent; 106 TIPS to 1e-6 real price; 109 FRNs within 2e-3 percent; QuantLib parity on calendars, day counts, price, FRN and callable. Details in `docs/`.

## 7. Trade-Off Analysis & Scalability Limits
Rust gives only 1.2x at scale because the Python request and row assembly now dominates; the next step is moving assembly into the kernel. Determinism costs a sequential per-row sum. The service is in-memory (Postgres deferred). Not modelled: call notice periods, credit-risky options, a multi-year Indian debt calendar (2025 only, and it raises outside coverage). Docker timing: a fully cold local build with `--no-cache` on a home connection took 5m54s (dominated by downloading the 245 MB Rust base image and `uv sync`, about 200 s each, in parallel stages); it exceeds the 3 minute target on a cold cache. With layers cached, or on GitHub Actions (about 50 s), it fits; the run itself takes 8 s. A prebuilt GHCR image is the planned fallback.

## 8. AI Assistance Audit Log
Claude Code wrote code and tests; every output was verified by the suite. Real flaws found and fixed:
1. Elasticity reported a 92% markup from a noisy slope; now quoted only when negative in at least 97.5% of client-cluster bootstrap resamples.
2. Hull-White `j_max` truncation gave negative probabilities with variable steps; removed.
3. Assumed compound stub discounting for Treasuries; 25 of 726 auctions missed. Treasury uses simple interest, now modelled.
4. Pooled OLS was biased by confounding through illiquidity; replaced by bond fixed effects with clustered errors.
5. FRN discount-margin sign was wrong for below-par bonds; exposed the shift and margin separately.
6. Compiled-kernel speedup was assumed; measurement showed Python overhead dominating, so the claim was cut to the measured 1.2x to 4x.
Full table: `docs/AI_AUDIT.md`.
