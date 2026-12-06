"""Curve-based valuation: discounting cash flows on a curve plus a constant Z-spread.

PV(z) = sum_j CF_j * DF(t_j) / DF(t_settle) * exp(-z * (t_j - t_settle)), z continuously compounded.
Shared by the batch engine (Z-spread output) and the risk module (key-rate durations).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np

from bondpricer.market.curve import DiscountCurve
from bondpricer.pricing.solver import rtsafe_decreasing
from bondpricer.types import BoolArray, FloatArray


def curve_pv(
    cash: FloatArray, pay_dates: Sequence[date], settlement: date, curve: DiscountCurve, z: float = 0.0
) -> float:
    t_pay = np.asarray([curve.year_fraction(d) for d in pay_dates])
    t_set = curve.year_fraction(settlement)
    df = curve.df(t_pay) / curve.df(np.asarray([t_set]))[0]
    return float(np.sum(cash * df * np.exp(-z * (t_pay - t_set))))


def solve_zspread(
    cash_rows: Sequence[FloatArray],
    pay_rows: Sequence[Sequence[date]],
    settlements: Sequence[date],
    dirty: FloatArray,
    curve: DiscountCurve,
) -> tuple[FloatArray, BoolArray]:
    """Z-spread per row matching the dirty price; columns accumulate left to right (deterministic)."""
    n = len(cash_rows)
    m = max(len(c) for c in cash_rows)
    tau = np.zeros((n, m))
    disc = np.zeros((n, m))
    cash = np.zeros((n, m))
    for i, (c, pays, s) in enumerate(zip(cash_rows, pay_rows, settlements, strict=True)):
        k = len(c)
        t_pay = np.asarray([curve.year_fraction(d) for d in pays])
        t_set = curve.year_fraction(s)
        tau[i, :k] = t_pay - t_set
        disc[i, :k] = curve.df(t_pay) / curve.df(np.asarray([t_set]))[0]
        cash[i, :k] = c

    def func(z: FloatArray) -> tuple[FloatArray, FloatArray]:
        p = np.zeros(n)
        d = np.zeros(n)
        for j in range(m):
            pv = cash[:, j] * disc[:, j] * np.exp(-z * tau[:, j])
            p += pv
            d -= pv * tau[:, j]
        return p - dirty, d

    return rtsafe_decreasing(func, np.zeros(n), f_tol=1e-12 * np.maximum(1.0, dirty))
