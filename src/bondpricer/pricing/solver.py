"""Vectorised safeguarded Newton (rtsafe) root finder.

Why not plain Newton: deep discount bonds and near-boundary yields make Newton
overshoot into the singular region 1 + y/f <= 0.  We keep a sign-change bracket
[lo, hi] and fall back to bisection whenever the Newton step leaves it, so
convergence is guaranteed whenever the target is attainable.

Every row evolves independently and converged rows are frozen, which makes the
result for a bond independent of what else is in the batch (bitwise).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from bondpricer.types import BoolArray, FloatArray

YIELD_LO = -0.5
YIELD_HI = 10.0
MAX_ITER = 200

# func(x) -> (f(x), f'(x)); f must be strictly decreasing in x.
DecreasingFunc = Callable[[FloatArray], tuple[FloatArray, FloatArray]]


def rtsafe_decreasing(
    func: DecreasingFunc,
    x0: FloatArray,
    lo: float = YIELD_LO,
    hi: float = YIELD_HI,
    x_tol: float = 1e-15,
    f_tol: FloatArray | float = 1e-13,
) -> tuple[FloatArray, BoolArray]:
    """Solve f(x) = 0 for strictly decreasing f. Returns (x, converged_mask)."""
    n = x0.shape[0]
    lo_a: FloatArray = np.full(n, lo)
    hi_a: FloatArray = np.full(n, hi)
    with np.errstate(all="ignore"):
        f_lo, _ = func(lo_a)
        f_hi, _ = func(hi_a)
    valid = np.isfinite(f_lo) & np.isfinite(f_hi) & (f_lo > 0.0) & (f_hi < 0.0)

    x = np.clip(x0, lo + 1e-9, hi - 1e-9)
    done = ~valid  # invalid rows are frozen immediately and reported as not converged
    converged = np.zeros(n, dtype=bool)
    f_tol_a = np.broadcast_to(np.asarray(f_tol, dtype=float), (n,))

    for _ in range(MAX_ITER):
        with np.errstate(all="ignore"):
            f, df = func(x)
        hit = valid & ~done & (np.abs(f) <= f_tol_a)
        converged |= hit
        done |= hit
        if done.all():
            break
        pos = f > 0.0  # f decreasing: positive means root lies to the right
        lo_a = np.where(done, lo_a, np.where(pos, x, lo_a))
        hi_a = np.where(done, hi_a, np.where(pos, hi_a, x))
        with np.errstate(all="ignore"):
            newton = x - f / df
        use_bisect = ~np.isfinite(newton) | (newton <= lo_a) | (newton >= hi_a) | (df == 0.0)
        x_new = np.where(use_bisect, 0.5 * (lo_a + hi_a), newton)
        small = np.abs(x_new - x) <= x_tol * np.maximum(1.0, np.abs(x))
        collapsed = (hi_a - lo_a) <= x_tol * np.maximum(1.0, np.abs(x))
        stalled = valid & ~done & (small | collapsed)
        converged |= stalled
        done |= stalled
        x = np.where(done, x, x_new)
        if done.all():
            break
    return x, converged
