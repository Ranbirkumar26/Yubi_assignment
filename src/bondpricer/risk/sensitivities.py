"""Curve sensitivities: effective duration/convexity and key-rate durations.

Bumps are applied to continuously compounded zero rates, DF'(t) = DF(t) exp(-b(t) t),
with the bond's Z-spread held fixed.  Key-rate bumps are triangular (tent) functions
with flat extension beyond the first and last key tenor, so the tents sum to one
everywhere and sum(KRD) equals the parallel (effective) duration by construction.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from bondpricer.market.curve import DiscountCurve
from bondpricer.pricing.zspread import curve_pv
from bondpricer.types import FloatArray

DEFAULT_KEY_TENORS: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)
BUMP = 1e-4


@dataclass(frozen=True)
class ShiftedCurve:
    """A curve with a zero-rate bump function applied on top."""

    base: DiscountCurve
    bump: Callable[[FloatArray], FloatArray]

    def df(self, t: FloatArray) -> FloatArray:
        t = np.asarray(t, dtype=np.float64)
        out: FloatArray = self.base.df(t) * np.exp(-self.bump(t) * t)
        return out

    def year_fraction(self, d: date) -> float:
        return self.base.year_fraction(d)


def tent_weights(t: FloatArray, keys: Sequence[float], k: int) -> FloatArray:
    """Weight of key tenor k at times t; flat extension past the first and last key."""
    xs = np.asarray(keys, dtype=np.float64)
    ys = np.zeros(len(xs))
    ys[k] = 1.0
    out: FloatArray = np.interp(t, xs, ys)  # np.interp clamps to the end values
    return out


@dataclass(frozen=True)
class KeyRateResult:
    tenors: tuple[float, ...]
    krd: FloatArray  # years, one per key tenor
    effective_duration: float
    effective_convexity: float
    dirty_price: float


def key_rate_durations(
    cash: FloatArray,
    pay_dates: Sequence[date],
    settlement: date,
    curve: DiscountCurve,
    z_spread: float,
    key_tenors: Sequence[float] = DEFAULT_KEY_TENORS,
    bump: float = BUMP,
) -> KeyRateResult:
    def price(bump_fn: Callable[[FloatArray], FloatArray]) -> float:
        return curve_pv(cash, pay_dates, settlement, ShiftedCurve(curve, bump_fn), z_spread)

    def tent_bump(k: int, size: float) -> Callable[[FloatArray], FloatArray]:
        return lambda t: size * tent_weights(t, key_tenors, k)

    base = price(lambda t: np.zeros_like(t))
    krds = np.empty(len(key_tenors))
    for k in range(len(key_tenors)):
        up, dn = price(tent_bump(k, bump)), price(tent_bump(k, -bump))
        krds[k] = -(up - dn) / (2.0 * bump * base)
    up = price(lambda t: np.full_like(t, bump))
    dn = price(lambda t: np.full_like(t, -bump))
    eff_dur = -(up - dn) / (2.0 * bump * base)
    eff_conv = (up + dn - 2.0 * base) / (bump * bump * base)
    return KeyRateResult(tuple(key_tenors), krds, float(eff_dur), float(eff_conv), base)
