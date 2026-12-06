# Yubi Challenge: Problem 1, High-Precision Bond Pricing Engine

Deterministic, vectorised bond pricing for fixed, zero, step-up, amortising and callable bonds with exact day-count, schedule and business-day handling, analytic risk, curve/Z-spread valuation and a demand-elasticity estimator.

## Run (one command)

```bash
make run
```

Builds the pinned Docker image (Python 3.12.13, dependencies from `uv.lock` only) and runs the full pipeline on the sample data in `data/sample`. Without Docker: `make local-run` (needs `uv`). Tests: `make test` or `make docker-test`.

The pipeline prints, in order: (1) the sample book priced from clean prices with curve Z-spreads plus the demand-elasticity fit, (2) out-of-sample validation on two freshly generated books (seeds 999 and 31337) where true yields are recovered from prices, (3) latency/throughput benchmark. It exits non-zero if any validation yield is off by more than 1e-7. Outputs land in `out/` (`prices.csv`, `summary.json`, `benchmark.json`).

## Execution flow

```
termsheets.json --> TermSheet (pydantic, frozen, strict validation)
                        |
                 build_schedule()   cached per term sheet
                 backward grid from maturity, EOM rule, short/long stub,
                 business-day adjusted pay dates, amortisation balances
                        |
   quotes.csv --> build_scenarios()  one row per redemption scenario
                 (MATURITY + each call date), exponents w+j, cash flows
                        |
                 stack rows, sort by width, chunk (4096 rows)
                        |
          evaluate()  column-ordered kernel -> dirty price, dP/dy, d2P/dy2
          rtsafe      safeguarded Newton, bracket + bisection fallback
                        |
   curve_quotes.csv --> Curve (bootstrapped, log-linear DF) --> Z-spread
                        |
          per-request Result: clean/dirty/accrued, YTM, YTW + worst case,
          Macaulay/modified duration, convexity, DV01, price-yield elasticity
```

## Layout

| Path | Role |
| --- | --- |
| `src/bondpricer/daycount.py` | ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA, 30/360 US, 30E/360, 30E/360 ISDA |
| `calendar.py`, `schedule.py` | Business-day rolling, backward schedule generation |
| `termsheet.py` | Validated term-sheet models |
| `pricing.py`, `solver.py` | Cash-flow scenarios, pricing kernel, root finder |
| `curve.py` | Par-quote bootstrap, discount factors |
| `engine.py` | Batch engine, per-request error isolation |
| `elasticity.py` | Demand elasticity (HC1 OLS) and revenue-optimal markup |
| `datagen.py`, `reference.py`, `bench.py`, `cli.py` | Seeded generator, naive reference, benchmark, CLI |
| `tests/` | Unit, edge-case and property-based invariant tests |

## CLI

```bash
python -m bondpricer run --data data/sample --out out
python -m bondpricer gen --seed 4242 --bonds 1000 --out /tmp/book
python -m bondpricer validate --data /tmp/book
python -m bondpricer bench
```

## Conventions

* Yield: nominal annual, compounded at the coupon frequency. Dirty price is the sum of cash flow over (1 + y/f) to the power (w + j), with w the fractional first exponent.
* Coupon ownership is decided on unadjusted accrual dates; business-day adjustment only moves payment dates (used for curve discounting).
* Prices are per 100 of face outstanding at settlement.
* Z-spread is continuously compounded over the bootstrapped zero curve.
* Known limits: no ex-coupon periods, no floating or inflation-linked coupons, calendars are fixed-date rule based (movable holidays can be added with `register_calendar`).
