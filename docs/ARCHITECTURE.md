# Architecture

Layering is one-directional: `conventions` <- `instruments` <- `market` <- `pricing` <- `engine` <- `analytics` / `service` / `cli`. Nothing imports upward, which keeps each layer testable alone.

```
term sheet JSON -> instruments.union (FIXED | FRN | ILB, discriminated on instrument_type)
                         |
            instruments.schedule.build_schedule   cached per term sheet
                         |
        engine.batch.price_book   cash-plan cache (CashPlan per term sheet and settlement)
                         |
        pricing.backend  --- BONDPRICER_BACKEND=auto|rust|numpy
           |                         |
   pricing.kernel (numpy)     kernel/ (Rust, PyO3, rayon)
           |                         |
        yield solve (safeguarded Newton) -> price, YTM, YTW, duration, convexity, DV01
                         |
   market.curve / bootstrap -> Z-spread, KRD (risk.sensitivities)
   pricing.frn / inflation / hullwhite / callable -> FRN margins, ILB, OAS
   analytics.{panel,elasticity,hitratio,quoting} -> elasticity and optimal markup
   service (FastAPI) + dashboard (React) -> HTTP and UI over the same functions
```

## Design decisions that are not obvious

- **Rows, not bonds.** A callable bond becomes one row per redemption scenario (maturity plus each call date), so yield-to-worst is a minimum over rows and the kernel needs no branching on instrument shape.
- **CSR layout.** Rows are stored as concatenated exponents and cash flows with an offsets array. No padding, so a bond with 400 monthly flows does not tax a bond with 4.
- **Determinism.** Each row is summed sequentially in a fixed order, in both backends. Rayon parallelises across rows only. Results are therefore bitwise identical within a backend for any batch composition or thread count. Across backends libm and numpy `exp` differ in the last ulp, so parity is asserted at 1e-12 relative.
- **Error isolation.** A bad row yields a per-bond error in the result list. The batch never aborts.
- **Cash-plan cache.** Schedule expansion is the dominant Python cost. A plan stores the cash-flow arrays once; a new settlement only shifts the first live index and the stub exponent.
- **Hull-White lattice** has variable step lengths so every cash-flow and exercise date is a node. No `j_max` truncation (see AI_AUDIT).
- **Service** uses synchronous handlers in FastAPI's thread pool; the kernels release the GIL. State is an in-memory repository loaded from `data/`. Postgres is deferred, not rejected.

## Repository map

| Path | Role |
| --- | --- |
| `src/bondpricer/conventions/` | day counts, calendars (rule based and data based), ex-coupon |
| `src/bondpricer/instruments/` | term sheets, schedule generation, FRN and ILB models |
| `src/bondpricer/market/` | curve, interpolators, multi-curve bootstrap, CPI |
| `src/bondpricer/pricing/` | yield kernel, backend switch, Z-spread, FRN, ILB, Hull-White, callable |
| `src/bondpricer/risk/` | key-rate durations |
| `src/bondpricer/engine/` | batch engine, per-request error isolation |
| `src/bondpricer/analytics/` | elasticity (fixed effects, clustered SE), logit fill model, quoting |
| `src/bondpricer/service/` | FastAPI app, schemas, repository, Prometheus metrics |
| `kernel/` | Rust crate `bondpricer-core` |
| `dashboard/` | React + Vite + TypeScript UI |
| `tests/` | unit, properties, golden, QuantLib parity, market snapshots, kernel, service |
