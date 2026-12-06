"""Discount curve as knots plus a pluggable interpolator."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

import numpy as np

from bondpricer.market.interpolation import InterpKind, Interpolator, build_interpolator
from bondpricer.types import FloatArray


class DiscountCurve(Protocol):
    """What valuation code needs from a curve: discounting and a year-fraction clock."""

    def df(self, t: FloatArray) -> FloatArray: ...

    def year_fraction(self, d: date) -> float: ...


@dataclass(frozen=True)
class Curve:
    valuation_date: date
    times: FloatArray  # knot times in years (ACT/365F from valuation_date), times[0] == 0
    ln_df: FloatArray
    kind: InterpKind = InterpKind.LOG_LINEAR_DF
    _interp: Interpolator = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_interp", build_interpolator(self.kind, self.times, self.ln_df))

    def df(self, t: FloatArray) -> FloatArray:
        out: FloatArray = np.exp(self._interp.ln_df(np.asarray(t, dtype=np.float64)))
        return out

    def forward(self, t: FloatArray) -> FloatArray:
        """Instantaneous continuously compounded forward rate."""
        return self._interp.forward(np.asarray(t, dtype=np.float64))

    def simple_forward(self, t1: FloatArray, t2: FloatArray) -> FloatArray:
        """Simple (money-market) forward rate over [t1, t2]."""
        t1, t2 = np.asarray(t1, dtype=np.float64), np.asarray(t2, dtype=np.float64)
        out: FloatArray = (self.df(t1) / self.df(t2) - 1.0) / (t2 - t1)
        return out

    def zero_rate(self, t: float) -> float:
        if t <= 0:
            raise ValueError("zero rate needs t > 0")
        return float(-np.log(self.df(np.asarray([t]))[0]) / t)

    def year_fraction(self, d: date) -> float:
        return (d - self.valuation_date).days / 365.0

    @staticmethod
    def from_par_quotes(
        valuation_date: date,
        tenors: list[float],
        par_rates: list[float],
        kind: InterpKind = InterpKind.LOG_LINEAR_DF,
    ) -> Curve:
        """Single-curve bootstrap from semi-annual par quotes (deposit below one coupon period)."""
        from bondpricer.market.bootstrap import DepositQuote, ParBondQuote, Quote, bootstrap

        if len(tenors) != len(par_rates) or not tenors:
            raise ValueError("tenors and par_rates must be non-empty and equal length")
        quotes: list[Quote] = [
            DepositQuote(t, r) if t <= 0.5 else ParBondQuote(t, r, 2)
            for t, r in zip(tenors, par_rates, strict=True)
        ]
        return bootstrap(valuation_date, quotes, kind)
