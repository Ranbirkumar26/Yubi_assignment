"""Global curve bootstrap.

Sequential bootstrapping is exact only for log-linear discount factors, where a
new knot never changes earlier segments.  Monotone convex and any smoothing
scheme couple neighbours, so we solve for all knots at once: damped Newton with a
finite-difference Jacobian on the vector of par-quote residuals.  The same code
path serves every interpolator (for log-linear it converges in a couple of steps).

Multi-curve: swap quotes on a floating index are valued with forwards from the
curve being solved (projection) and discounting from an already-built curve.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol

import numpy as np

from bondpricer.errors import ConvergenceError
from bondpricer.market.curve import Curve
from bondpricer.market.interpolation import InterpKind
from bondpricer.types import FloatArray

_TOL = 1e-13
_MAX_ITER = 60


class Quote(Protocol):
    @property
    def tenor(self) -> float: ...

    @property
    def rate(self) -> float: ...

    def residual(self, curve: Curve, discount: Curve | None) -> float: ...


def _pay_times(tenor: float, freq: int) -> tuple[FloatArray, FloatArray]:
    step = 1.0 / freq
    pay = np.append(np.arange(step, tenor - 1e-9, step), tenor)
    return pay, np.diff(np.insert(pay, 0, 0.0))


@dataclass(frozen=True)
class DepositQuote:
    """Simple-interest deposit: DF(T) (1 + r T) = 1."""

    tenor: float
    rate: float

    def residual(self, curve: Curve, discount: Curve | None) -> float:
        return float(curve.df(np.asarray([self.tenor]))[0] * (1.0 + self.rate * self.tenor) - 1.0)


@dataclass(frozen=True)
class ParBondQuote:
    """Par fixed bond / OIS-style swap (freq=1 for annual OIS): coupons at rate on `freq`-spaced dates."""

    tenor: float
    rate: float
    freq: int = 2

    def residual(self, curve: Curve, discount: Curve | None) -> float:
        pay, accr = _pay_times(self.tenor, self.freq)
        dfs = curve.df(pay)
        return float(self.rate * np.sum(accr * dfs) + dfs[-1] - 1.0)


@dataclass(frozen=True)
class IborSwapQuote:
    """Fixed vs floating swap on a projection index, discounted on a separate curve.

    Par condition: sum_i (P_p(t_{i-1}) / P_p(t_i) - 1) P_d(t_i) = S sum_i delta_i P_d(t_i).
    """

    tenor: float
    rate: float
    freq: int = 4

    def residual(self, curve: Curve, discount: Curve | None) -> float:
        if discount is None:
            raise ValueError("IborSwapQuote needs a discount curve")
        pay, accr = _pay_times(self.tenor, self.freq)
        starts = np.insert(pay[:-1], 0, 0.0)
        pd = discount.df(pay)
        float_leg = np.sum((curve.df(starts) / curve.df(pay) - 1.0) * pd)
        return float(float_leg - self.rate * np.sum(accr * pd))


def bootstrap(
    valuation_date: date,
    quotes: Sequence[Quote],
    kind: InterpKind = InterpKind.LOG_LINEAR_DF,
    discount: Curve | None = None,
) -> Curve:
    qs = list(quotes)
    if not qs or any(b.tenor <= a.tenor for a, b in zip(qs, qs[1:], strict=False)) or qs[0].tenor <= 0:
        raise ValueError("quote tenors must be positive and strictly increasing")
    times = np.concatenate([[0.0], [q.tenor for q in qs]])

    def build(x: FloatArray) -> Curve:
        return Curve(valuation_date, times, np.concatenate([[0.0], x]), kind)

    def residuals(x: FloatArray) -> FloatArray:
        c = build(x)
        return np.array([q.residual(c, discount) for q in qs])

    x = np.array([-q.rate * q.tenor for q in qs])
    res = residuals(x)
    for _ in range(_MAX_ITER):
        if np.max(np.abs(res)) < _TOL:
            return build(x)
        jac = np.empty((len(qs), len(qs)))
        for j in range(len(qs)):
            h = 1e-7 * max(1.0, abs(x[j]))
            xp, xm = x.copy(), x.copy()
            xp[j] += h
            xm[j] -= h
            jac[:, j] = (residuals(xp) - residuals(xm)) / (2.0 * h)
        try:
            dx = np.linalg.solve(jac, -res)
        except np.linalg.LinAlgError as exc:
            raise ConvergenceError("bootstrap Jacobian is singular") from exc
        lam = 1.0
        while lam > 1e-4:
            trial = residuals(x + lam * dx)
            if np.max(np.abs(trial)) < np.max(np.abs(res)):
                break
            lam *= 0.5
        x, res = x + lam * dx, trial
    if np.max(np.abs(res)) >= 1e-10:
        raise ConvergenceError(f"bootstrap did not converge, max residual {np.max(np.abs(res)):.3e}")
    return build(x)
