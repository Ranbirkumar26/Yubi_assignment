"""Demand elasticity from RFQ data and the revenue-optimal markup.

Model: ln Q_i = a + e * ln(P_i / M_i) + eps_i, where Q is requested size, P the
quoted clean price and M the mid price.  Using the *relative* price removes the
cross-sectional price level (bonds trade at 80..130) that would otherwise
confound the slope with bond identity.

Estimation is OLS via lstsq with heteroskedasticity-robust (HC1) standard
errors, because RFQ sizes are heavy-tailed and the noise scale varies with size.

Optimal markup: with unit cost equal to mid, profit per unit of mid is
(1+m)^e * m, maximised at m* = -1 / (1 + e) for e < -1 (i.e. P* = M * e/(1+e),
the Lerner rule).  For |e| <= 1 demand is inelastic and no finite optimum exists.

The optimum is only reported when the whole 95% CI lies below -1.  A point
estimate of, say, -2 with CI [-4.8, 0.6] would otherwise imply a 92% markup
from pure noise (found by the inelastic-demand test), so we refuse to quote.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bondpricer.types import FloatArray


@dataclass(frozen=True)
class ElasticityFit:
    elasticity: float
    std_err: float
    ci95: tuple[float, float]
    intercept: float
    r_squared: float
    n: int
    optimal_markup_bps: float | None  # None unless demand is significantly elastic (CI upper < -1)


def fit_demand_elasticity(mid: FloatArray, quote: FloatArray, quantity: FloatArray) -> ElasticityFit:
    mid, quote, quantity = (np.asarray(a, dtype=float) for a in (mid, quote, quantity))
    if not (len(mid) == len(quote) == len(quantity)):
        raise ValueError("mid, quote, quantity must have equal length")
    ok = (
        np.isfinite(mid)
        & np.isfinite(quote)
        & np.isfinite(quantity)
        & (mid > 0)
        & (quote > 0)
        & (quantity > 0)
    )
    n = int(ok.sum())
    if n < 10:
        raise ValueError(f"need at least 10 valid observations, got {n}")
    x = np.log(quote[ok] / mid[ok])
    y = np.log(quantity[ok])
    if np.ptp(x) < 1e-12:
        raise ValueError("no price variation: elasticity is not identified")
    design = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    xtx_inv = np.linalg.inv(design.T @ design)
    meat = design.T @ (design * (resid**2)[:, None])
    cov = (n / (n - 2)) * xtx_inv @ meat @ xtx_inv  # HC1
    se = float(np.sqrt(cov[1, 1]))
    e = float(beta[1])
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else 0.0
    ci = (e - 1.96 * se, e + 1.96 * se)
    opt = -1.0 / (1.0 + e) * 1e4 if ci[1] < -1.0 else None
    return ElasticityFit(e, se, ci, float(beta[0]), r2, n, opt)
