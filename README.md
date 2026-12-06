# Yubi Challenge: Problem 1, High-Precision Bond Pricing Engine

Deterministic bond pricing platform: fixed, zero, step-up, amortising, floating-rate, inflation-linked, callable and putable bonds, with exact day-count, calendar and ex-coupon handling, analytic risk, curve valuation, option-adjusted spread, an RFQ demand-elasticity and quoting model, a FastAPI service and a React dashboard. The hot path runs on a Rust kernel (PyO3) with a numpy fallback.

## Run

```bash
make run          # Docker: pull the CI-built image (falls back to a source build), run the pipeline
make run-build    # Docker: always build from source (about 6 min cold)
make serve        # API and dashboard on http://localhost:8000 (docs at /docs)
make local-run    # same pipeline without Docker (needs uv)
make test         # python tests
make test-all     # python, cargo, dashboard
make bench        # throughput and latency
```

The pipeline (`python -m bondpricer all`) prices the sample book, validates out of sample on two freshly generated books (true yields recovered from prices, non-zero exit above 1e-7), fits the elasticity panel and optimal quote, and runs the benchmark. Outputs land in `out/`.

Dependencies are pinned with `==` in `pyproject.toml` and locked in `uv.lock`; Rust in `Cargo.lock`; the dashboard in `pnpm-lock.yaml`. The Docker image builds the Rust wheel and the dashboard in separate stages and installs only the wheel and static files into the runtime stage.

Backend selection: `BONDPRICER_BACKEND=auto|rust|numpy`. Results are bitwise identical within a backend and agree to 1e-12 relative across backends.

## Execution flow

```
term sheet -> schedule (cached) -> cash plan (cached) -> rows (one per redemption scenario)
  -> backend kernel (rust | numpy): price, safeguarded Newton yield, risk
  -> per-request result (errors isolated per bond)
  -> optional: curve Z-spread, key-rate durations, FRN margin, ILB, Hull-White OAS
```

See `docs/ARCHITECTURE.md` for design decisions, `docs/CONVENTIONS.md` for formulas, `docs/VALIDATION.md` for the external checks, `docs/BENCHMARKS.md` for performance and `docs/AI_AUDIT.md` for the AI assistance log.

## CLI

```bash
python -m bondpricer run --data data/sample --out out
python -m bondpricer gen --seed 4242 --bonds 1000 --out /tmp/book
python -m bondpricer validate --data /tmp/book
python -m bondpricer bench [--scaling]
python -m bondpricer quote --rfq 20000
python -m bondpricer serve --port 8000
```

## Tests

272 tests: unit, hypothesis properties, golden published examples, QuantLib parity (dev only), Treasury market snapshots, Rust versus numpy parity, service contract tests. CI (`.github/workflows/ci.yml`) runs python on both backends, cargo fmt, clippy and tests, dashboard typecheck, tests and build, and the Docker build.
