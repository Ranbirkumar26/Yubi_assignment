"""Logistic fill probability fitted by IRLS (Newton on the log-likelihood).

Implemented directly rather than via statsmodels/sklearn: the model is one screen of linear
algebra, and a dependency would add a pinned heavy wheel for no capability.  A small ridge on
non-intercept coefficients keeps the Hessian invertible under (quasi) separation; it is reported
via `ridge` so the bias it introduces is explicit.  Verified against a closed-form saturated
model (group proportions) and a known generating process in the tests.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bondpricer.types import FloatArray


def sigmoid(z: FloatArray) -> FloatArray:
    out: FloatArray = 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=np.float64)))  # overflow free
    return out


@dataclass(frozen=True)
class LogitFit:
    names: tuple[str, ...]
    coef: FloatArray
    std_err: FloatArray
    log_likelihood: float
    iterations: int
    ridge: float

    def predict(self, x: FloatArray) -> FloatArray:
        return sigmoid(np.asarray(x, dtype=np.float64) @ self.coef)

    def index(self, name: str) -> int:
        return self.names.index(name)


def fit_logit(
    x: FloatArray,
    y: FloatArray,
    names: Sequence[str],
    ridge: float = 1e-8,
    max_iter: int = 50,
    tol: float = 1e-10,
) -> LogitFit:
    """`x` includes the intercept column; coefficients are penalised by `ridge` except column 0."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(y) or x.shape[1] != len(names):
        raise ValueError("shape mismatch between x, y and names")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("y must be 0/1")
    n, k = x.shape
    pen = np.full(k, ridge)
    pen[0] = 0.0
    beta: FloatArray = np.zeros(k)
    prev_ll = -math.inf
    ll = prev_ll
    it = 0
    for _ in range(max_iter):
        it += 1
        eta = x @ beta
        p = sigmoid(eta)
        w = np.maximum(p * (1.0 - p), 1e-12)
        grad = x.T @ (y - p) - pen * beta
        hess = (x * w[:, None]).T @ x + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        beta += step
        pc = np.clip(sigmoid(x @ beta), 1e-15, 1 - 1e-15)
        ll = float(np.sum(y * np.log(pc) + (1 - y) * np.log1p(-pc)))
        if abs(ll - prev_ll) < tol * (1.0 + abs(ll)) and float(np.max(np.abs(step))) < 1e-8:
            break
        prev_ll = ll
    p = sigmoid(x @ beta)
    w = np.maximum(p * (1.0 - p), 1e-12)
    cov = np.linalg.inv((x * w[:, None]).T @ x + np.diag(pen))
    return LogitFit(tuple(names), beta, np.sqrt(np.diag(cov)), ll, it, ridge)


def log_loss(p: FloatArray, y: FloatArray) -> float:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1 - 1e-15)
    yy = np.asarray(y, dtype=np.float64)
    return float(-np.mean(yy * np.log(pc) + (1 - yy) * np.log1p(-pc)))


def brier(p: FloatArray, y: FloatArray) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)) ** 2))


@dataclass(frozen=True)
class CalibrationBin:
    lo: float
    hi: float
    n: int
    mean_predicted: float
    observed_rate: float


def calibration_table(p: FloatArray, y: FloatArray, bins: int = 10) -> list[CalibrationBin]:
    """Equal-count bins by predicted probability; empty bins cannot occur with quantile edges."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    out: list[CalibrationBin] = []
    for chunk in np.array_split(order, bins):
        if len(chunk) == 0:
            continue
        out.append(
            CalibrationBin(
                float(p[chunk].min()),
                float(p[chunk].max()),
                len(chunk),
                float(p[chunk].mean()),
                float(y[chunk].mean()),
            )
        )
    return out
