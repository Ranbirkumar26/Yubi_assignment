# Yubi Problem 1: bond pricing platform

Decision log, deferred features and conventions for this repo. Read before asking questions it answers.

## Decisions
- 2026-12-06: Problem 1 (bond pricing), Python 3.12 + uv, deps pinned with == in pyproject and uv.lock.
- v1 scoped for a same-day cutoff and pushed; deadline then moved to next week, so v2 expands scope (see plan: service, dashboard, Rust kernel, QuantLib parity, FRN, ILB, OAS).
- Yield convention: nominal annual, compounded at coupon frequency; coupon ownership decided on unadjusted accrual dates; prices per 100 of outstanding face.
- Schedule generation lives in `instruments/` (it consumes the term sheet), not `conventions/`, to keep layering one-directional: conventions <- instruments <- market <- pricing <- engine.
- Optimal markup is quoted only when the whole 95% CI of the elasticity is below -1 (a noisy e < -1 produced a spurious 92% markup in v1 testing).
- Determinism: within a backend, results are bitwise identical across batch composition and thread count; across backends parity is 1e-13 relative.
- Free tier only: no paid services.
- macOS note: iCloud-synced Desktop can flag venv `.pth` files hidden so Python ignores them; pytest uses `pythonpath = ["src", "tests"]` and Makefile uses PYTHONPATH.

## Deferred (not rejected)
- Indian G-sec auction snapshot if RBI releases are not machine readable.
- Postgres persistence for the service (in-memory repository for now).
- Credit-risky / option-adjusted callable with stochastic credit.

## Conventions
- No emojis, no em dashes in docs, UI copy, commits.
- Comments explain why, not what. ruff + mypy strict must pass; tests green at every commit.

## P1 decisions (2026-12-06)
- Calendars: TARGET and US_GOVT are rule based and match QuantLib over 2000-2045 (found and encoded: Good Friday open when on the 1st-7th, Saturday Veterans Day not observed, three one-off closures). Indian settlement holidays are data based, coverage-bounded to 2025 (NSE Clearing table); querying outside coverage raises instead of assuming "no holidays". Full multi-year RBI/NSE debt calendar is deferred.
- Ex-coupon: N business days before the payment date; accrued turns negative, live coupon excluded.
- Curves: three interpolators (log-linear DF, linear zero, monotone convex per Hagan-West); global Newton bootstrap so non-local interpolators reprice all quotes; multi-curve via IborSwapQuote on a separate discount curve.
- Key-rate durations: tent bumps on zero rates with Z-spread fixed; they partition unity so the sum equals effective duration.

## P2 decisions (2026-12-06)
- Validation anchors: TreasuryDirect auction snapshots (726 notes/bonds, 2018-2026, `data/market/`, fetched by `scripts/fetch_treasury.py`, tests never hit the network), QuantLib 1.44 parity (dev only), hand-checkable golden cases.
- Found by repricing reopenings: Treasury discounts the fractional first period with simple interest (31 CFR 356 App. B). Added `TermSheet.stub_compounding` (COMPOUND default = street/ICMA, SIMPLE = Treasury). With SIMPLE all 726 auctions match published yield to 4e-7 pct; with COMPOUND 25 miss by up to 1e-3 pct (negative control test keeps this honest).
- Yield time is measured on unadjusted accrual dates; QuantLib measures it to the adjusted payment date. Parity tests set QuantLib paymentConvention to Unadjusted and document why.
- Known, quantified convention difference: 30/360 US settling on the 31st (stub = 225/360 here, 224/360 in QuantLib = 1 - accrued). About 1e-4 of price on those dates only.

## P3 decisions (2026-12-06)
- Instruments: discriminated union on `instrument_type` (FIXED default, FRN, ILB) in `instruments/union.py`; the fixed batch engine is unchanged, FRN and ILB have their own pricers (`pricing/frn.py`, `pricing/inflation.py`) and are dispatched together in the service layer (P7).
- FRN: fixing in advance, projected from a projection curve over unadjusted accrual dates, caps/floors via Bachelier (normal vol) on the forward, `required_margin` (curve based) and `flat_index_margin` (Treasury convention: fixed bond at index + spread, DM = yield - index). QuantLib FloatingRateBond parity incl caps/floors to 1e-6 on weekday schedules. QuantLib shifts weekend index value dates; this engine does not (documented in the test).
- FRN validation against 109 Treasury auctions: exact (<5e-5 pct) when settling on a period start; reopenings mid-period within 2e-3 pct because the current coupon's fixing is not in the snapshot.
- ILB: TIPS reference CPI (3 month lag, daily interpolation), index ratio, real-yield quote convention, nominal valuation with breakeven curve, deflation floor as normal put on the index ratio. Validated on 106 TIPS auctions: real price 1e-6, index ratio 5e-6, base CPI rule. 2 auctions skipped for the missing Oct 2025 CPI print (BLS lapse); no fallback formula applied silently.
- No QuantLib parity for ILB (CPI bond setup is heavy and the Treasury data is the stronger anchor); logged here, not rejected.

## P4 decisions (2026-12-06)
- Hull-White 1F trinomial lattice (`pricing/hullwhite.py`) with variable step lengths so every cash-flow and exercise date is a lattice node; exactly calibrated to the curve by forward induction (tree reprices every discount bond to 1e-12, hence a straight bond equals curve PV).
- No j_max truncation: it assumes uniform dt and produced negative probabilities with variable steps. Branching to the nearest node keeps p >= 1/24. Cost is +-i nodes per step, fine at 48 steps/year (OAS solve ~0.3s); the Rust kernel (P5) takes over the heavy path.
- Callable/putable are Bermudan on coupon payment dates, price per 100 of balance after scheduled amortisation, evaluated on the continuation value ex that date's coupon. `TermSheet.puts` added; the yield engine ignores puts.
- OAS = parallel zero-rate shift applied before calibration (equals Z-spread without options). Effective duration/convexity by central bumps with recalibration at fixed OAS.
- Parity: QuantLib CallableFixedRateBond with TreeCallableFixedRateBondEngine agrees within 1.1e-3 per 100 (asserted 2e-3); the gap is discretisation, worst at the money.
- Deferred (not rejected): call notice periods; settlement different from the curve valuation date on the lattice; "callable/putable with call price expressed dirty".

## P5 decisions (2026-12-06)
- Rust kernel lives in `kernel/` (crate `bondpricer-core`, PyO3 abi3 + rayon + numpy crate, built by maturin as a separate optional wheel). `pricing/backend.py` selects it (`BONDPRICER_BACKEND=auto|rust|numpy`); NumPy stays as readable reference and fallback.
- Kernel scope: batched yield evaluate and safeguarded-Newton solve over CSR rows (no padding), and the whole Hull-White lattice (build, calibrate, price, exercise). Each row is independent and accumulates left to right: bitwise independent of batch composition and thread count (tests, incl. RAYON_NUM_THREADS 1/3/8). Cross-backend agreement 1e-12 relative.
- Profiling found the batch bottleneck was Python hashing, not numerics: hashing frozen pydantic term sheets and the Schedule dataclass for lru_cache keys cost 45% of runtime. Fix: cash-plan cache keyed on the term sheet and per-bond preparation once per `price_book` call. NumPy 48k to 78k bonds/s, Rust 66k to 88k bonds/s; single-call p50 476 us (NumPy) vs 26 us (Rust).
- ENVIRONMENT (important): the Desktop folder is iCloud-synced and file reads there stall intermittently under heavy churn (venv, cargo target). The working copy is `~/dev/yubi-bond` (clone of the GitHub repo, push from there), venv at `~/.venvs/yubi-bond` (UV_PROJECT_ENVIRONMENT), Cargo target at `~/.cache/yubi-cargo-target` (CARGO_TARGET_DIR). The Desktop checkout is stale after P4. Build the extension with `env -u CONDA_PREFIX VIRTUAL_ENV=$HOME/.venvs/yubi-bond maturin develop --release -m kernel/Cargo.toml`.
- Deferred (not rejected): batching OAS solves across bonds in Rust; vectorised scenario construction in Rust; cross-compiled wheels (the Docker image builds the wheel from source).
- Docker: two stages (python slim + rust 1.95.0 toolchain copied in, `uv build --wheel kernel`; runtime installs the wheel, no compiler). Verified: container reports backend `rust`. Cold `--no-cache` build 2m30s on aarch64 (first build with image pulls took longer, 8m), run ~5s, so `make run` is inside the 3 minute budget but with thin margin; fallback if CI shows worse: publish image to GHCR (P9).

## P6 decisions (2026-12-06)
- Elasticity: bond fixed effects (within transform) plus tier controls, CR1 errors clustered by client, t interval with G-1 df (`analytics/panel.py`). `datagen.generate_rfq_panel` builds the confounding on purpose (dealer markup and request size both depend on bond illiquidity). Result on seed 2026: FE -150.3 (CI -156.8..-143.8) vs pooled OLS -635 for a truth of -150.
- Fill model: logistic by IRLS in numpy (`analytics/hitratio.py`), no statsmodels dependency; tiny ridge on non-intercept terms, reported on the fit. Checked against the saturated two-group model and a known generating process.
- Quoting: maximise m * P(fill|m) (log-concave, golden section); client-cluster bootstrap CI; the markup is withheld unless the slope is negative in at least 97.5% of resamples. Holdout: log loss, Brier and equal-count calibration bins vs base rate.
- The original pooled `fit_demand_elasticity` stays as the RFQ-CSV baseline used by `run`; `quote` and the `all` pipeline add the panel analysis.
- Deferred (not rejected): empirical-Bayes partial pooling of segment elasticities; per-client heterogeneous elasticity; using real RFQ data (none available, generator only).

## P7 decisions (2026-12-06)
- Service: FastAPI 0.165.2 + uvicorn 0.55.0 (httpx dev only for TestClient). Handlers are sync `def` so Starlette's thread pool runs them and the kernels release the GIL; concurrency invariant tested (16 threads equal sequential, bitwise).
- State: in-memory `Repository` loaded from `data/` (override with BONDPRICER_DATA), curves content-addressed by sha256 of quotes so bootstrap is idempotent. Postgres persistence stays deferred.
- Dispatch on `instrument_type`: FIXED via the batch engine, FRN via `value_frn` (+ `margin_shift_bps`, `curve_discount_margin_bps` when a price is given; the solver's additive coupon shift is negative for a below-par quote, so the DM is its mirror), ILB via real-yield/real-price quote. Batch endpoint is fixed-rate only and says so (422).
- Errors: BondPricerError and ValueError become 422 with the engine message, unknown ids 404, a missing CPI month stays an error (no fallback).
- Metrics: hand-written Prometheus text (counter by matched route template, histogram, in-flight gauge); no client library.
- `python -m bondpricer serve`, `make serve`; static dashboard mounted from BONDPRICER_STATIC when set (P8).

## P8 decisions (2026-12-06)
- Dashboard: React 19 + Vite 8 + TypeScript (strict), no chart or UI library; charts are hand-written SVG (two fewer dependencies, inspectable). Views: Book (batch priced, sortable, error rows), Bond (price-yield, key-rate durations, cash flows), Curves (three interpolators), Elasticity (FE vs pooled, quote, calibration). Served by FastAPI from BONDPRICER_STATIC; Docker has a Node stage producing dist/.
- Verified in the browser pane against the live service, no console errors. vitest covers formatting; tsc strict is the type gate. Deferred (not rejected): eslint config, component tests with a DOM environment, benchmarks page.

## P9 decisions (2026-12-06)
- Scaling benchmark (`bench --scaling`): median of 7 with IQR, backend switched via BONDPRICER_BACKEND. Rust is only ~1.2x numpy at 1M bonds and 3.9x at 1k; Python row assembly is the ceiling. Reported as measured.
- Docker verification blocked 2026-12-06 by a full host disk (Docker Desktop containerd I/O error). Dockerfile with Node stage is unverified locally; GitHub CI docker job (cold runner) builds and runs it in ~50s, inside the 3 minute budget. Measured locally after the disk was freed: cold --no-cache build 5m54s (network bound: rust base image pull ~220s, uv sync ~200s, parallel stages), run 8s, dashboard served at / and /healthz ok. Exceeds 3 min cold, so CI now publishes a multi-arch (amd64 native, arm64 native) image to ghcr.io/ranbirkumar26/yubi-bond; `make run` pulls it (anonymous pull verified, 1m46s clean) and falls back to a source build; `make run-build` forces source.
- Deferred (not rejected): move row assembly into the Rust kernel; GHCR prebuilt image if cold build exceeds 3 minutes.
