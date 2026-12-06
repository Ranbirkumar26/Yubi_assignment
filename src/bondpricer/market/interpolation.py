"""Discount-curve interpolators acting on knots (t_i, ln DF_i), t_0 = 0, ln DF_0 = 0.

Three schemes, because the choice is a modelling decision that moves forwards
(and therefore FRN and swap valuations) even when every input quote is repriced:
* LOG_LINEAR_DF : piecewise-constant forwards.  Simple, local, but sawtooth forwards.
* LINEAR_ZERO   : linear in continuously compounded zero rate.
* MONOTONE_CONVEX: Hagan and West (2006).  Local, repriced knots exactly, forwards
  continuous and non-negative whenever the input discrete forwards are.

Extrapolation: flat zero rate for the first two, flat instantaneous forward for
monotone convex (the paper's convention).
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from bondpricer.types import FloatArray


class InterpKind(StrEnum):
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    LINEAR_ZERO = "LINEAR_ZERO"
    MONOTONE_CONVEX = "MONOTONE_CONVEX"


class Interpolator:
    """Evaluate ln DF(t) and the instantaneous forward f(t) = -d ln DF / dt."""

    def __init__(self, times: FloatArray, ln_df: FloatArray) -> None:
        if len(times) < 2 or times[0] != 0.0 or ln_df[0] != 0.0:
            raise ValueError("knots must start at (0, 0) and have at least one more point")
        if np.any(np.diff(times) <= 0):
            raise ValueError("knot times must be strictly increasing")
        self.times = np.asarray(times, dtype=np.float64)
        self.ln_df_knots = np.asarray(ln_df, dtype=np.float64)

    def ln_df(self, t: FloatArray) -> FloatArray:
        raise NotImplementedError

    def forward(self, t: FloatArray) -> FloatArray:
        raise NotImplementedError


class LogLinearDF(Interpolator):
    def ln_df(self, t: FloatArray) -> FloatArray:
        t = np.asarray(t, dtype=np.float64)
        inside = np.interp(t, self.times, self.ln_df_knots)
        t_last, l_last = self.times[-1], self.ln_df_knots[-1]
        return np.where(t > t_last, l_last * t / t_last, inside)

    def forward(self, t: FloatArray) -> FloatArray:
        t = np.asarray(t, dtype=np.float64)
        slopes = -np.diff(self.ln_df_knots) / np.diff(self.times)
        idx = np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(slopes) - 1)
        beyond = -self.ln_df_knots[-1] / self.times[-1]  # flat zero => forward equals zero rate at t_last
        out: FloatArray = np.where(t >= self.times[-1], beyond, slopes[idx])
        return out


class LinearZero(Interpolator):
    def __init__(self, times: FloatArray, ln_df: FloatArray) -> None:
        super().__init__(times, ln_df)
        # zero rate at t = 0 is undefined; extend the first zero rate flat to the origin
        z = -self.ln_df_knots[1:] / self.times[1:]
        self._zt = np.concatenate([[0.0], self.times[1:]])
        self._z = np.concatenate([[z[0]], z])

    def _zero(self, t: FloatArray) -> FloatArray:
        out: FloatArray = np.asarray(np.interp(t, self._zt, self._z), dtype=np.float64)  # clamps => flat ends
        return out

    def ln_df(self, t: FloatArray) -> FloatArray:
        t = np.asarray(t, dtype=np.float64)
        out: FloatArray = -self._zero(t) * t
        return out

    def forward(self, t: FloatArray) -> FloatArray:
        t = np.asarray(t, dtype=np.float64)
        h = 1e-6
        lo, hi = np.maximum(t - h, 0.0), t + h
        out: FloatArray = -(self.ln_df(hi) - self.ln_df(lo)) / (hi - lo)
        return out


class MonotoneConvex(Interpolator):
    def __init__(self, times: FloatArray, ln_df: FloatArray) -> None:
        super().__init__(times, ln_df)
        t, ld = self.times, self.ln_df_knots
        n = len(t) - 1
        h = np.diff(t)
        fd = -np.diff(ld) / h  # discrete forwards f^d_i, i = 1..n stored at index i-1
        f = np.empty(n + 1)
        if n >= 2:
            w = h[:-1] / (h[:-1] + h[1:])  # (t_i - t_{i-1}) / (t_{i+1} - t_{i-1})
            f[1:n] = w * fd[1:] + (1.0 - w) * fd[:-1]
        f[0] = fd[0] - 0.5 * ((f[1] if n >= 2 else fd[0]) - fd[0])
        f[n] = fd[n - 1] - 0.5 * ((f[n - 1] if n >= 2 else fd[n - 1]) - fd[n - 1])
        if np.all(fd >= 0.0):  # positivity amendment is only meaningful for non-negative inputs
            f[0] = max(0.0, min(2.0 * fd[0], f[0]))
            f[n] = max(0.0, min(2.0 * fd[n - 1], f[n]))
            for i in range(1, n):
                f[i] = max(0.0, min(2.0 * fd[i - 1], 2.0 * fd[i], f[i]))
        self._fd, self._f, self._h = fd, f, h
        self._g0 = f[:-1] - fd
        self._g1 = f[1:] - fd

    @staticmethod
    def _zone(g0: float, g1: float) -> int:
        if g0 == 0.0 and g1 == 0.0:
            return 0
        if (g0 >= 0 and -0.5 * g0 >= g1 >= -2.0 * g0) or (g0 <= 0 and -0.5 * g0 <= g1 <= -2.0 * g0):
            return 1
        if (g0 < 0 and g1 > -2.0 * g0) or (g0 > 0 and g1 < -2.0 * g0):
            return 2
        if (g0 > 0 and 0 > g1 > -0.5 * g0) or (g0 < 0 and 0 < g1 < -0.5 * g0):
            return 3
        return 4

    @staticmethod
    def _ratio(num: FloatArray, den: float) -> FloatArray:
        """max(num / den, 0), taking the limit 0 when the piece has zero width (eta at 0 or 1)."""
        if abs(den) < 1e-300:
            return np.zeros_like(num)
        out: FloatArray = np.clip(num / den, 0.0, None)
        return out

    @staticmethod
    def g_and_integral(g0: float, g1: float, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        """The paper's g(x) on [0, 1] and its running integral G(x); G(1) == 0 by construction."""
        zone = MonotoneConvex._zone(g0, g1)
        x = np.asarray(x, dtype=np.float64)
        if zone == 0:
            return np.zeros_like(x), np.zeros_like(x)
        if zone == 1:
            g = g0 * (1 - 4 * x + 3 * x**2) + g1 * (-2 * x + 3 * x**2)
            big = g0 * (x - 2 * x**2 + x**3) + g1 * (-(x**2) + x**3)
            return g, big
        if zone == 2:
            eta = (g1 + 2 * g0) / (g1 - g0)
            u = MonotoneConvex._ratio(x - eta, 1 - eta)
            g = np.where(x <= eta, g0, g0 + (g1 - g0) * u**2)
            big = g0 * x + np.where(x <= eta, 0.0, (g1 - g0) * (1 - eta) / 3.0 * u**3)
            return g, big
        if zone == 3:
            eta = 3 * g1 / (g1 - g0)
            u = MonotoneConvex._ratio(eta - x, eta)
            g = np.where(x < eta, g1 + (g0 - g1) * u**2, g1)
            first = g1 * x + (g0 - g1) * eta / 3.0 * (1 - u**3)
            at_eta = g1 * eta + (g0 - g1) * eta / 3.0
            big = np.where(x < eta, first, at_eta + g1 * (x - eta))
            return g, big
        eta = g1 / (g1 + g0)
        a = -g0 * g1 / (g0 + g1)
        u_left = MonotoneConvex._ratio(eta - x, eta)
        u_right = MonotoneConvex._ratio(x - eta, 1 - eta)
        g = np.where(x < eta, a + (g0 - a) * u_left**2, a + (g1 - a) * u_right**2)
        left = a * x + (g0 - a) * eta / 3.0 * (1 - u_left**3)
        at_eta = a * eta + (g0 - a) * eta / 3.0
        right = at_eta + a * (x - eta) + (g1 - a) * (1 - eta) / 3.0 * u_right**3
        return g, np.where(x < eta, left, right)

    def _locate(self, t: FloatArray) -> tuple[NDArray[np.intp], FloatArray]:
        idx = np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self._h) - 1)
        return idx, (t - self.times[idx]) / self._h[idx]

    def ln_df(self, t: FloatArray) -> FloatArray:
        t = np.asarray(t, dtype=np.float64)
        out = np.empty_like(t)
        t_last = self.times[-1]
        inside = t <= t_last
        idx, x = self._locate(np.where(inside, t, t_last))
        for i in np.unique(idx):
            m = idx == i
            _, big = self.g_and_integral(self._g0[i], self._g1[i], x[m])
            tt = self.times[i] + x[m] * self._h[i]
            out[m] = self.ln_df_knots[i] - (tt - self.times[i]) * self._fd[i] - self._h[i] * big
        out = np.where(inside, out, self.ln_df_knots[-1] - (t - t_last) * self._f[-1])
        result: FloatArray = out
        return result

    def forward(self, t: FloatArray) -> FloatArray:
        t = np.asarray(t, dtype=np.float64)
        out = np.empty_like(t)
        inside = t <= self.times[-1]
        idx, x = self._locate(np.where(inside, t, self.times[-1]))
        for i in np.unique(idx):
            m = idx == i
            g, _ = self.g_and_integral(self._g0[i], self._g1[i], x[m])
            out[m] = self._fd[i] + g
        result: FloatArray = np.where(inside, out, self._f[-1])
        return result


def build_interpolator(kind: InterpKind, times: FloatArray, ln_df: FloatArray) -> Interpolator:
    if kind is InterpKind.LOG_LINEAR_DF:
        return LogLinearDF(times, ln_df)
    if kind is InterpKind.LINEAR_ZERO:
        return LinearZero(times, ln_df)
    return MonotoneConvex(times, ln_df)
