"""Independent, deliberately naive pure-Python reference.

Used by tests (parity against the vectorised kernel with a different algorithm:
bisection instead of Newton, math.pow loops instead of numpy) and as the
benchmark baseline.  Never used by the engine.
"""

from __future__ import annotations

import math


def dirty_price(y: float, freq: int, expo: list[float], cash: list[float]) -> float:
    base = 1.0 + y / freq
    return sum(c * math.pow(base, -e) for e, c in zip(expo, cash, strict=True))


def solve_yield_bisect(target_dirty: float, freq: int, expo: list[float], cash: list[float]) -> float:
    lo, hi = -0.5, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if dirty_price(mid, freq, expo, cash) > target_dirty:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def dirty_price_simple(y: float, freq: int, w: float, whole: list[float], cash: list[float]) -> float:
    """Treasury form: simple interest on the fractional first period, `whole` holds integer periods."""
    base = 1.0 + y / freq
    return sum(c * math.pow(base, -j) for j, c in zip(whole, cash, strict=True)) / (1.0 + w * y / freq)
