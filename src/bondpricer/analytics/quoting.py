"""Markup that maximises expected profit, with bootstrap uncertainty and a refusal rule.

Expected profit of quoting markup m on an RFQ of given size is  size * mid * m * P(fill | m, x).
With a logit fill model P = sigmoid(a + b*m), log of m*P is concave in m (ln m and ln sigmoid
are both concave), so the optimum is unique and a golden-section search on the log is safe.  If
the fitted slope b is not negative there is no interior optimum: every extra basis point both
earns more and does not lose fills, which is an extrapolation artefact, not advice.

The recommendation is withheld unless the clustered bootstrap says the slope is negative in at
least 97.5% of resamples, mirroring the "quote only when significant" guard on elasticity
(a noisy estimate once implied a spurious 92% markup).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bondpricer.analytics.hitratio import (
    CalibrationBin,
    LogitFit,
    brier,
    calibration_table,
    fit_logit,
    log_loss,
)
from bondpricer.datagen import RfqPanel
from bondpricer.types import FloatArray, IntArray

FEATURES = ("intercept", "markup_bp", "ln_size_mm", "tier_hedge_fund", "tier_bank")
MAX_MARKUP_BP = 500.0
_PHI = (math.sqrt(5.0) - 1.0) / 2.0


def design_matrix(markup_bp: FloatArray, size: FloatArray, tier: IntArray) -> FloatArray:
    n = len(markup_bp)
    cols = [
        np.ones(n),
        np.asarray(markup_bp, dtype=np.float64),
        np.log(np.asarray(size, dtype=np.float64) / 1e6),
        (np.asarray(tier) == 1).astype(np.float64),
        (np.asarray(tier) == 2).astype(np.float64),
    ]
    out: FloatArray = np.column_stack(cols)
    return out


def panel_design(panel: RfqPanel, rows: IntArray | None = None) -> tuple[FloatArray, FloatArray]:
    sel = slice(None) if rows is None else rows
    x = design_matrix(panel.markup[sel] * 1e4, panel.size[sel], panel.tier[sel])
    return x, panel.filled[sel].astype(np.float64)


def fit_hit_model(panel: RfqPanel, rows: IntArray | None = None) -> LogitFit:
    x, y = panel_design(panel, rows)
    return fit_logit(x, y, FEATURES)


def optimal_markup_bp(fit: LogitFit, ln_size_mm: float, tier: int) -> float | None:
    """Argmax over [0, MAX_MARKUP_BP] of m * P(fill); None when the slope is not negative."""
    b = float(fit.coef[fit.index("markup_bp")])
    if b >= 0.0:
        return None
    base = (
        float(fit.coef[0])
        + float(fit.coef[fit.index("ln_size_mm")]) * ln_size_mm
        + (float(fit.coef[fit.index("tier_hedge_fund")]) if tier == 1 else 0.0)
        + (float(fit.coef[fit.index("tier_bank")]) if tier == 2 else 0.0)
    )

    def neg_log_profit(m: float) -> float:
        z = base + b * m
        # ln sigmoid(z) written to avoid overflow for large |z|
        ln_sig = -math.log1p(math.exp(-z)) if z > -30 else z
        return -(math.log(m) + ln_sig)

    lo, hi = 1e-9, MAX_MARKUP_BP
    c, d = hi - _PHI * (hi - lo), lo + _PHI * (hi - lo)
    fc, fd = neg_log_profit(c), neg_log_profit(d)
    for _ in range(200):
        if hi - lo < 1e-9:
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - _PHI * (hi - lo)
            fc = neg_log_profit(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + _PHI * (hi - lo)
            fd = neg_log_profit(d)
    m = 0.5 * (lo + hi)
    return None if m >= MAX_MARKUP_BP - 1e-6 else m


@dataclass(frozen=True)
class QuoteRecommendation:
    markup_bp: float | None
    ci95_bp: tuple[float, float] | None
    slope_per_bp: float
    slope_ci95: tuple[float, float]
    share_negative: float
    n_boot: int
    reason: str


def recommend_markup(
    panel: RfqPanel,
    size: float,
    tier: int,
    n_boot: int = 200,
    seed: int = 0,
) -> QuoteRecommendation:
    """Cluster bootstrap over clients (the unit that repeats), refitting the logit each time."""
    ln_size = math.log(size / 1e6)
    point = fit_hit_model(panel)
    slope = float(point.coef[point.index("markup_bp")])
    rng = np.random.default_rng(seed)
    clients = np.unique(panel.client)
    by_client = {int(c): np.flatnonzero(panel.client == c) for c in clients}
    slopes: list[float] = []
    optima: list[float] = []
    for _ in range(n_boot):
        picks = rng.choice(clients, size=len(clients), replace=True)
        rows = np.concatenate([by_client[int(c)] for c in picks])
        f = fit_hit_model(panel, rows)
        slopes.append(float(f.coef[f.index("markup_bp")]))
        m = optimal_markup_bp(f, ln_size, tier)
        if m is not None:
            optima.append(m)
    s_lo, s_hi = (float(v) for v in np.percentile(slopes, [2.5, 97.5]))
    share_neg = float(np.mean(np.asarray(slopes) < 0.0))
    if share_neg < 0.975 or len(optima) < 0.975 * n_boot:
        return QuoteRecommendation(
            None, None, slope, (s_lo, s_hi), share_neg, n_boot,
            "withheld: fill probability not significantly decreasing in markup",
        )  # fmt: skip
    m_point = optimal_markup_bp(point, ln_size, tier)
    if m_point is None:
        return QuoteRecommendation(
            None, None, slope, (s_lo, s_hi), share_neg, n_boot, "withheld: no interior optimum"
        )
    lo, hi = (float(v) for v in np.percentile(optima, [2.5, 97.5]))
    return QuoteRecommendation(m_point, (lo, hi), slope, (s_lo, s_hi), share_neg, n_boot, "quoted")


@dataclass(frozen=True)
class HoldoutReport:
    n_train: int
    n_test: int
    log_loss_model: float
    log_loss_base_rate: float
    brier_model: float
    brier_base_rate: float
    calibration: list[CalibrationBin]


def holdout_report(panel: RfqPanel, seed: int = 0, test_fraction: float = 0.3) -> HoldoutReport:
    n = len(panel.filled)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    cut = int(round(n * (1.0 - test_fraction)))
    train, test = np.sort(perm[:cut]), np.sort(perm[cut:])
    fit = fit_hit_model(panel, train)
    x_te, y_te = panel_design(panel, test)
    p = fit.predict(x_te)
    base = np.full(len(test), float(panel.filled[train].mean()))
    return HoldoutReport(
        cut, len(test), log_loss(p, y_te), log_loss(base, y_te), brier(p, y_te), brier(base, y_te),
        calibration_table(p, y_te),
    )  # fmt: skip
