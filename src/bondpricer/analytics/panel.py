"""Demand elasticity with bond fixed effects and client-clustered errors.

Model: ln Q_i = e * ln(1 + m_i) + alpha_bond(i) + gamma_tier(i) + eps_i.

Why fixed effects: markup is set partly from bond liquidity, which also drives request size, so
the pooled slope is biased (see `datagen.RfqPanel`).  Subtracting each bond's mean (the within
transform) removes every bond-level cause exactly, leaving only quote-to-quote variation.

Why clustered errors: one client sends many RFQs and its idiosyncratic appetite repeats, so
observations are not independent.  CR1 sandwich over clients with the usual G/(G-1) small
sample correction; degrees of freedom for the interval are G-1 (t, not normal) because the
effective sample is the number of clients.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bondpricer.types import FloatArray, IntArray

# Two-sided 97.5% t quantiles; beyond 120 degrees of freedom the normal value is within 0.5%.
_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
    10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
}  # fmt: skip


def t975(df: int) -> float:
    if df < 1:
        raise ValueError("degrees of freedom must be positive")
    if df > 120:
        return 1.96
    key = max(k for k in _T975 if k <= df)
    return _T975[key]


@dataclass(frozen=True)
class PanelFit:
    elasticity: float
    std_err: float
    ci95: tuple[float, float]
    n: int
    n_bonds: int
    n_clusters: int
    within_r_squared: float


def _demean(v: FloatArray, groups: IntArray, n_groups: int) -> FloatArray:
    counts = np.bincount(groups, minlength=n_groups).astype(np.float64)
    means = np.bincount(groups, weights=v, minlength=n_groups) / np.maximum(counts, 1.0)
    out: FloatArray = v - means[groups]
    return out


def fit_fixed_effects(
    log_price_ratio: FloatArray,
    quantity: FloatArray,
    bond: IntArray,
    cluster: IntArray,
    controls: FloatArray | None = None,
) -> PanelFit:
    """Within estimator of the price coefficient; `controls` (n x k) are demeaned alongside it."""
    x = np.asarray(log_price_ratio, dtype=np.float64)
    q = np.asarray(quantity, dtype=np.float64)
    bond = np.asarray(bond, dtype=np.int64)
    cluster = np.asarray(cluster, dtype=np.int64)
    if not (len(x) == len(q) == len(bond) == len(cluster)):
        raise ValueError("all inputs must have equal length")
    ok = np.isfinite(x) & np.isfinite(q) & (q > 0)
    x, q, bond, cluster = x[ok], q[ok], bond[ok], cluster[ok]
    cols = [x[:, None]]
    if controls is not None:
        c = np.asarray(controls, dtype=np.float64)[ok]
        cols.append(c if c.ndim == 2 else c[:, None])
    design = np.hstack(cols)
    n, k = design.shape
    y = np.log(q)
    _, bond_idx = np.unique(bond, return_inverse=True)
    n_bonds = int(bond_idx.max()) + 1
    _, cl_idx = np.unique(cluster, return_inverse=True)
    n_cl = int(cl_idx.max()) + 1
    if n_cl < 3:
        raise ValueError("need at least 3 clusters for clustered inference")
    # Singleton bonds carry no within variation; they stay in (demeaned to zero) and cost a df.
    xd = np.column_stack([_demean(design[:, j], bond_idx, n_bonds) for j in range(k)])
    yd = _demean(y, bond_idx, n_bonds)
    if float(np.ptp(xd[:, 0])) < 1e-12:
        raise ValueError("no within-bond price variation: elasticity is not identified")
    beta, *_ = np.linalg.lstsq(xd, yd, rcond=None)
    resid = yd - xd @ beta
    bread = np.linalg.inv(xd.T @ xd)
    scores = xd * resid[:, None]
    g = np.zeros((n_cl, k))
    np.add.at(g, cl_idx, scores)
    meat = g.T @ g
    dof = (n - 1) / max(n - n_bonds - k, 1)
    cov = (n_cl / (n_cl - 1)) * dof * bread @ meat @ bread
    se = math.sqrt(float(cov[0, 0]))
    e = float(beta[0])
    tcrit = t975(n_cl - 1)
    ss_tot = float(np.sum(yd**2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else 0.0
    return PanelFit(e, se, (e - tcrit * se, e + tcrit * se), n, n_bonds, n_cl, r2)


def pooled_slope(log_price_ratio: FloatArray, quantity: FloatArray) -> float:
    """Naive pooled OLS slope, kept as the comparison that shows the confounding bias."""
    x = np.asarray(log_price_ratio, dtype=np.float64)
    y = np.log(np.asarray(quantity, dtype=np.float64))
    xc = x - x.mean()
    return float(np.sum(xc * (y - y.mean())) / np.sum(xc * xc))
