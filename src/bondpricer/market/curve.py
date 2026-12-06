"""Zero curve bootstrapped from par-rate quotes.

Log-linear interpolation of discount factors (piecewise-constant forwards) is
used because it is arbitrage-free by construction (DF stays positive and
decreasing for non-negative forwards) and keeps the bootstrap a sequence of 1-D
monotone root problems, solved here by bisection for determinism.
Beyond the last knot the continuously compounded zero rate is held flat.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import partial

import numpy as np

from bondpricer.errors import ConvergenceError
from bondpricer.types import FloatArray

COUPONS_PER_YEAR = 2


def _par_residual(
    df_t: float,
    *,
    rate: float,
    pay_t: FloatArray,
    accr: FloatArray,
    kt: FloatArray,
    kl: FloatArray,
    tenor: float,
) -> float:
    """Par-bond pricing error when the candidate knot at `tenor` has discount factor df_t."""
    l_t = np.log(df_t)
    # interp over (previous knots + candidate knot) is log-linear inside the new segment
    dfs = np.exp(np.interp(pay_t, np.append(kt, tenor), np.append(kl, l_t)))
    return float(rate * np.sum(accr * dfs) + dfs[-1] - 1.0)


@dataclass(frozen=True)
class Curve:
    valuation_date: date
    times: FloatArray  # knot times in years, times[0] == 0
    ln_df: FloatArray

    def df(self, t: FloatArray) -> FloatArray:
        t = np.asarray(t, dtype=float)
        inside = np.interp(t, self.times, self.ln_df)
        t_last, l_last = self.times[-1], self.ln_df[-1]
        beyond = l_last * t / t_last
        return np.asarray(np.exp(np.where(t > t_last, beyond, inside)), dtype=np.float64)

    def zero_rate(self, t: float) -> float:
        if t <= 0:
            raise ValueError("zero rate needs t > 0")
        return float(-np.log(self.df(np.asarray([t]))[0]) / t)

    @staticmethod
    def from_par_quotes(valuation_date: date, tenors: list[float], par_rates: list[float]) -> Curve:
        if len(tenors) != len(par_rates) or not tenors:
            raise ValueError("tenors and par_rates must be non-empty and equal length")
        if any(b <= a for a, b in zip(tenors, tenors[1:], strict=False)) or tenors[0] <= 0:
            raise ValueError("tenors must be positive and strictly increasing")
        times = [0.0]
        ln_df = [0.0]
        step = 1.0 / COUPONS_PER_YEAR
        for tenor, rate in zip(tenors, par_rates, strict=True):
            if tenor <= step:
                # Single cash flow: simple money-market discounting.
                times.append(tenor)
                ln_df.append(-np.log1p(rate * tenor))
                continue
            pay_t = np.append(np.arange(step, tenor - 1e-9, step), tenor)
            accr = np.diff(np.insert(pay_t, 0, 0.0))
            kt, kl = np.asarray(times), np.asarray(ln_df)

            residual = partial(_par_residual, rate=rate, pay_t=pay_t, accr=accr, kt=kt, kl=kl, tenor=tenor)
            lo, hi = 1e-9, 2.0
            if not (residual(lo) < 0.0 < residual(hi)):
                raise ConvergenceError(f"cannot bootstrap tenor {tenor}: par condition has no root")
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if residual(mid) < 0.0:
                    lo = mid
                else:
                    hi = mid
            times.append(tenor)
            ln_df.append(float(np.log(0.5 * (lo + hi))))
        return Curve(valuation_date, np.asarray(times), np.asarray(ln_df))
