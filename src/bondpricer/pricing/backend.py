"""Numeric backend selection: compiled Rust kernel when available, NumPy reference otherwise.

`BONDPRICER_BACKEND` = `auto` (default: Rust if importable), `rust` (fail loudly if missing) or
`numpy`.  The two backends are the same algorithms; the NumPy one is kept as the readable
reference and as the fallback for platforms without a wheel.  Contract, enforced by tests:
* within a backend, a row's result is bitwise independent of batch composition and thread count;
* across backends, results agree to 1e-12 relative (libm and NumPy differ in the last ulp of exp
  and log, and the solver stops on a residual tolerance, so exact equality is not promised).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from types import ModuleType

import numpy as np

from bondpricer.errors import PricingError
from bondpricer.pricing import kernel as _numpy_kernel
from bondpricer.pricing.hullwhite import Exercise
from bondpricer.pricing.kernel import Kernel, Rows
from bondpricer.pricing.solver import YIELD_HI, YIELD_LO, rtsafe_decreasing
from bondpricer.types import BoolArray, FloatArray

_core: ModuleType | None
try:
    import bondpricer_core
except ImportError:  # pragma: no cover - exercised when the wheel is absent
    _core = None
else:
    _core = bondpricer_core


def _requested() -> str:
    mode = os.environ.get("BONDPRICER_BACKEND", "auto").lower()
    if mode not in {"auto", "rust", "numpy"}:
        raise PricingError(f"BONDPRICER_BACKEND must be auto, rust or numpy, got {mode!r}")
    return mode


def active() -> str:
    mode = _requested()
    if mode == "numpy":
        return "numpy"
    if _core is None:
        if mode == "rust":
            raise PricingError("BONDPRICER_BACKEND=rust but the bondpricer_core extension is not installed")
        return "numpy"
    return "rust"


def evaluate(y: FloatArray, rows: Rows) -> Kernel:
    if active() == "numpy":
        return _numpy_kernel.evaluate(y, rows)
    assert _core is not None
    expo, cash, offsets = rows.csr
    p, d1, d2, mac = _core.yield_evaluate(
        np.ascontiguousarray(y), expo, cash, offsets, rows.freq, rows.simple_w
    )
    return Kernel(p, d1, d2, mac)


def solve_yields(tgt: FloatArray, mode_price: BoolArray, rows: Rows) -> tuple[FloatArray, BoolArray]:
    """Yield per row: solved from the dirty-price target in price mode, passed through otherwise."""
    if not mode_price.any():
        return tgt.copy(), np.ones(len(tgt), dtype=bool)
    if active() == "rust":
        assert _core is not None
        expo, cash, offsets = rows.csr
        y, ok = _core.yield_solve(
            np.ascontiguousarray(tgt), mode_price, expo, cash, offsets, rows.freq, rows.simple_w,
            YIELD_LO, YIELD_HI, 0.05,
        )  # fmt: skip
        return y, ok

    def func(x: FloatArray) -> tuple[FloatArray, FloatArray]:
        kx = _numpy_kernel.evaluate(x, rows)
        return kx.dirty - np.where(mode_price, tgt, 0.0), kx.d1

    solved, conv = rtsafe_decreasing(func, np.full(len(tgt), 0.05), f_tol=1e-12 * np.maximum(1.0, tgt))
    return np.where(mode_price, solved, tgt), np.where(mode_price, conv, True)


def hw_value(
    times: FloatArray,
    a: float,
    sigma: float,
    p: FloatArray,
    cash: Mapping[int, float],
    exercise: Mapping[int, Exercise],
) -> tuple[float, float]:
    """(value with exercise, value without) on the Hull-White lattice, Rust backend only."""
    assert _core is not None
    n = len(times)
    cash_a = np.zeros(n)
    for i, c in cash.items():
        cash_a[i] = c
    kind = np.zeros(n, dtype=np.int64)
    price = np.zeros(n)
    for i, ex in exercise.items():
        kind[i] = 1 if ex.is_call else 2
        price[i] = ex.price
    v_ex, v_plain = _core.hw_value(times, a, sigma, p, cash_a, kind, price)
    return float(v_ex), float(v_plain)
