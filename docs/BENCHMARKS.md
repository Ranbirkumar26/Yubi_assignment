# Benchmarks

Environment: arm64 Darwin, 8 CPUs, Python 3.12.13, numpy 2.2.6. Each figure is the median of 7 runs with one untimed warm-up; IQR shown. Workload: clean price to yield with risk, 600 distinct term sheets tiled to the batch size, schedule and cash-plan caches warm. Raw data: `docs/benchmark_scaling.json`. Regenerate with `python -m bondpricer bench --scaling`.

| Backend | Bonds | Bonds/s (median) | IQR |
| --- | ---: | ---: | ---: |
| numpy | 1,000 | 28,701 | 192 |
| numpy | 10,000 | 60,086 | 2,557 |
| numpy | 100,000 | 83,247 | 1,800 |
| numpy | 1,000,000 | 84,887 | 1,854 |
| rust | 1,000 | 110,624 | 2,603 |
| rust | 10,000 | 118,201 | 6,148 |
| rust | 100,000 | 102,548 | 1,037 |
| rust | 1,000,000 | 99,549 | 2,250 |

Naive pure-Python bisection reference (same rows): 3,396 bonds/s.

## Reading these numbers

- Rust is about 1.2x numpy at large books and 3.9x at 1,000 bonds. Per-bond solve cost is small in both backends, so the end-to-end ceiling is the Python side (request handling and row assembly), not the kernel. This is inferred from the flat rust curve and the earlier profile, not from a fresh profile of this run. It is the reason the compiled kernel does not give an order of magnitude end to end.
- Throughput rises with batch size for numpy because fixed per-call overhead amortises, then flattens past 100k.
- Against the naive reference the speedup is about 25x (numpy) to 30x (rust).
- Single call latency (`python -m bondpricer bench`): p50 26 us on rust, 485 us on numpy. The cash-plan cache removed the schedule rebuild from the hot path.

## Limits

One process on a laptop, synthetic book, no network. Service latency under HTTP concurrency is not reported here; request overhead in FastAPI dominates there.
