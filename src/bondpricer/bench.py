"""Latency and throughput measurement.

Reports end-to-end numbers (schedule + scenario build + solve + risk), because a
kernel-only number hides the Python-side cost that dominates at small batch size.
Baseline is the naive pure-Python bisection in `reference`, run on the same rows.
"""

from __future__ import annotations

import os
import platform
import statistics
import time
from collections.abc import Sequence
from datetime import date

import numpy as np

from bondpricer import reference
from bondpricer.datagen import generate
from bondpricer.engine import Request, price_book
from bondpricer.instruments.schedule import build_schedule
from bondpricer.pricing.kernel import build_scenarios
from bondpricer.types import Row


def _pct(samples_ns: list[int], q: float) -> float:
    return float(np.percentile(np.asarray(samples_ns, dtype=float), q)) / 1e3  # microseconds


def run_benchmark(n_bonds: int = 20000, n_single: int = 1500, seed: int = 7) -> Row:
    ds = generate(seed, 600, 10)
    book = {t.bond_id: t for t in ds.termsheets}
    base = [
        Request(
            q["bond_id"], date.fromisoformat(q["settlement_date"]), clean_price=float(q["mid_clean_price"])
        )
        for q in ds.quotes
    ]
    reqs = [base[i % len(base)] for i in range(n_bonds)]

    cold: list[int] = []
    for ts in book.values():  # cold cost of one schedule build + scenario construction
        build_schedule.cache_clear() if len(cold) == 0 else None
        t = time.perf_counter_ns()
        build_schedule(ts)
        cold.append(time.perf_counter_ns() - t)
    price_book(book, reqs)  # warm numpy and every distinct schedule
    t0 = time.perf_counter()
    res = price_book(book, reqs)
    batch_s = time.perf_counter() - t0
    failures = sum(1 for r in res if r.error)

    samples: list[int] = []
    for i in range(n_single):
        r = reqs[i % len(reqs)]
        t = time.perf_counter_ns()
        price_book(book, [r])
        samples.append(time.perf_counter_ns() - t)

    # Baseline: per-bond Python solve on identical scenario rows.
    sub = reqs[:300]
    t0 = time.perf_counter()
    for r in sub:
        ts = book[r.bond_id]
        sc = build_scenarios(ts, build_schedule(ts), r.settlement)[0]
        assert r.clean_price is not None
        reference.solve_yield_bisect(r.clean_price + sc.accrued, sc.freq, sc.expo.tolist(), sc.cash.tolist())
    ref_per_bond = (time.perf_counter() - t0) / len(sub)

    return {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "platform": platform.system(),
        },
        "workload": {
            "batch_bonds": n_bonds,
            "distinct_term_sheets": len(book),
            "single_calls": n_single,
            "mode": "clean price -> yield, risk, no curve; schedule cache warm",
        },
        "batch_bonds_per_sec": n_bonds / batch_s,
        "batch_failures": failures,
        "single_latency_us": {
            "p50": _pct(samples, 50),
            "p95": _pct(samples, 95),
            "p99": _pct(samples, 99),
            "mean": statistics.fmean(samples) / 1e3,
        },
        "cold_schedule_build_us": {"p50": _pct(cold, 50), "p99": _pct(cold, 99)},
        "reference_python_bonds_per_sec": 1.0 / ref_per_bond,
        "speedup_vs_reference": (n_bonds / batch_s) * ref_per_bond,
    }


def _median_iqr(samples: list[float]) -> tuple[float, float]:
    a = np.asarray(samples, dtype=float)
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return float(med), float(q3 - q1)


def run_scaling(
    sizes: Sequence[int] = (1_000, 10_000, 100_000, 1_000_000), repeats: int = 7, seed: int = 7
) -> Row:
    """Throughput versus book size for each backend, median and IQR over `repeats` runs.

    The batch is a tiled sample book, so distinct schedules stay constant (600) while the request
    count grows: this isolates per-bond cost and the effect of the cash-plan cache from schedule
    construction.  The backend is switched through the same environment variable users set, so
    the numbers describe the code path the service runs.  Each size gets one untimed warm-up.
    """
    ds = generate(seed, 600, 10)
    book = {t.bond_id: t for t in ds.termsheets}
    base = [
        Request(
            q["bond_id"], date.fromisoformat(q["settlement_date"]), clean_price=float(q["mid_clean_price"])
        )
        for q in ds.quotes
    ]
    previous = os.environ.get("BONDPRICER_BACKEND")
    out: list[Row] = []
    try:
        for backend in ("numpy", "rust"):
            os.environ["BONDPRICER_BACKEND"] = backend
            try:
                from bondpricer.pricing import backend as _b

                _b.active()
            except Exception:  # extension not installed: report the gap instead of faking a number
                continue
            for n in sizes:
                reqs = [base[i % len(base)] for i in range(n)]
                price_book(book, reqs)
                runs: list[float] = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    price_book(book, reqs)
                    runs.append(n / (time.perf_counter() - t0))
                med, iqr = _median_iqr(runs)
                out.append({"backend": backend, "bonds": n, "bonds_per_sec_median": med, "iqr": iqr})
    finally:
        if previous is None:
            os.environ.pop("BONDPRICER_BACKEND", None)
        else:
            os.environ["BONDPRICER_BACKEND"] = previous
    sub = base[:300]
    t0 = time.perf_counter()
    for r in sub:
        ts = book[r.bond_id]
        sc = build_scenarios(ts, build_schedule(ts), r.settlement)[0]
        assert r.clean_price is not None
        reference.solve_yield_bisect(r.clean_price + sc.accrued, sc.freq, sc.expo.tolist(), sc.cash.tolist())
    return {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "platform": platform.system(),
            "cpus": os.cpu_count(),
        },
        "repeats": repeats,
        "results": out,
        "reference_python_bonds_per_sec": len(sub) / (time.perf_counter() - t0),
    }
