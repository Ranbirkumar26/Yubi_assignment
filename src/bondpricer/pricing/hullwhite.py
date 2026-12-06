"""Hull-White one-factor trinomial lattice, calibrated exactly to a discount curve.

Model: dr = (theta(t) - a r) dt + sigma dW, with r = alpha(t) + x and x an Ornstein-Uhlenbeck
process (dx = -a x dt + sigma dW).  The tree is built on x with per-step spacing
dx' = sqrt(3 V(dt)), V(dt) = sigma^2 (1 - exp(-2 a dt)) / (2a), and each node branches to the
nearest node of the next step plus or minus one, which keeps all probabilities positive for
any step lengths (|offset| <= 1/2 node, so p_d, p_u >= 1/24).  The classic j_max truncation is
deliberately not applied: it is derived for uniform steps and breaks positivity when step
lengths vary; the lattice instead grows to +-i nodes, which is cheap at pricing resolutions.
Steps may have different lengths so cash-flow and exercise dates sit exactly on lattice time
points, with no date snapping.

Calibration is by forward induction on Arrow-Debreu prices Q: alpha_i is the value that makes the
tree price the zero-coupon bond maturing at t_{i+1} equal to the curve's discount factor, so any
cash-flow stream priced on the tree (without exercise) equals its curve PV to rounding error.
That identity is the primary correctness test for the lattice.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bondpricer.errors import PricingError
from bondpricer.types import FloatArray

IntArray = NDArray[np.int64]
_MIN_PROB = -1e-12


@dataclass(frozen=True)
class _Step:
    dt: float
    dx: float  # node spacing at this step
    j: IntArray  # node indices at this step
    child: IntArray  # centre child index (next step's index space) per node
    pu: FloatArray
    pm: FloatArray
    pd: FloatArray


@dataclass(frozen=True)
class Exercise:
    """Bermudan exercise right at a lattice step: issuer call (min) or holder put (max)."""

    is_call: bool
    price: float  # value of the balance outstanding, same units as the cash flows


@dataclass(frozen=True)
class Lattice:
    times: FloatArray
    steps: tuple[_Step, ...]
    final_j: IntArray

    @staticmethod
    def build(times: Sequence[float] | FloatArray, a: float, sigma: float) -> Lattice:
        if sigma <= 0.0 or a < 0.0:
            raise PricingError("Hull-White needs sigma > 0 and mean reversion a >= 0")
        t = np.asarray(times, dtype=np.float64)
        if t[0] != 0.0 or np.any(np.diff(t) <= 0.0):
            raise PricingError("lattice times must start at 0 and be strictly increasing")
        steps: list[_Step] = []
        j: IntArray = np.zeros(1, dtype=np.int64)
        dx = 0.0
        for i in range(len(t) - 1):
            dt = float(t[i + 1] - t[i])
            var = (
                sigma * sigma * dt
                if a < 1e-12
                else sigma * sigma * (1.0 - math.exp(-2.0 * a * dt)) / (2.0 * a)
            )
            dxn = math.sqrt(3.0 * var)
            mu = j * dx * math.exp(-a * dt)
            k = np.rint(mu / dxn).astype(np.int64)
            e = (mu - k * dxn) / dxn
            pu = (1.0 / 3.0 + e * e + e) / 2.0
            pd = (1.0 / 3.0 + e * e - e) / 2.0
            pm = 2.0 / 3.0 - e * e
            if min(pu.min(), pm.min(), pd.min()) < _MIN_PROB:
                raise PricingError("negative branching probability: reduce dt or raise mean reversion")
            steps.append(_Step(dt, dx, j, k, pu, pm, pd))
            j = np.arange(k.min() - 1, k.max() + 2, dtype=np.int64)
            dx = dxn
        return Lattice(t, tuple(steps), j)

    def _next_offset(self, i: int) -> int:
        nxt = self.steps[i + 1].j if i + 1 < len(self.steps) else self.final_j
        return int(nxt[0])

    def calibrate(self, df: Callable[[FloatArray], FloatArray]) -> FloatArray:
        """alpha_i per step so the tree discount factors equal df at every lattice time."""
        p = df(self.times)
        alpha = np.empty(len(self.steps))
        q: FloatArray = np.ones(1)
        for i, s in enumerate(self.steps):
            alpha[i] = math.log(float(np.sum(q * np.exp(-s.j * s.dx * s.dt))) / p[i + 1]) / s.dt
            w = q * np.exp(-(alpha[i] + s.j * s.dx) * s.dt)
            off = self._next_offset(i)
            size = len(self.steps[i + 1].j) if i + 1 < len(self.steps) else len(self.final_j)
            q = np.asarray(
                np.bincount(s.child + 1 - off, weights=w * s.pu, minlength=size)
                + np.bincount(s.child - off, weights=w * s.pm, minlength=size)
                + np.bincount(s.child - 1 - off, weights=w * s.pd, minlength=size),
                dtype=np.float64,
            )
        return alpha

    def price(
        self,
        alpha: FloatArray,
        cash: Mapping[int, float],
        exercise: Mapping[int, Exercise] | None = None,
    ) -> float:
        """Backward induction.  At a step: discount, apply exercise to the continuation value,
        then add that step's cash, so a coupon paid on an exercise date is received either way."""
        exercise = exercise or {}
        n = len(self.steps)
        v: FloatArray = np.full(len(self.final_j), cash.get(n, 0.0))
        for i in range(n - 1, -1, -1):
            s = self.steps[i]
            idx = s.child - self._next_offset(i)
            cont = s.pu * v[idx + 1] + s.pm * v[idx] + s.pd * v[idx - 1]
            v = cont * np.exp(-(alpha[i] + s.j * s.dx) * s.dt)
            ex = exercise.get(i)
            if ex is not None:
                v = np.minimum(v, ex.price) if ex.is_call else np.maximum(v, ex.price)
            if i in cash:
                v = v + cash[i]
        return float(v[0])


def time_grid(event_times: Sequence[float], steps_per_year: int) -> tuple[FloatArray, dict[float, int]]:
    """Lattice times containing every event time; returns the grid and event -> step index."""
    if steps_per_year < 1:
        raise PricingError("steps_per_year must be positive")
    times = [0.0]
    index: dict[float, int] = {}
    prev = 0.0
    for e in sorted(set(event_times)):
        if e <= prev:
            raise PricingError("event times must be strictly positive and distinct")
        n = max(1, math.ceil((e - prev) * steps_per_year - 1e-9))
        times.extend(np.linspace(prev, e, n + 1)[1:].tolist())
        index[e] = len(times) - 1
        prev = e
    return np.asarray(times), index
