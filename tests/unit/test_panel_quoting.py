import numpy as np
import pytest

from bondpricer.analytics.hitratio import calibration_table, fit_logit, log_loss, sigmoid
from bondpricer.analytics.panel import fit_fixed_effects, pooled_slope, t975
from bondpricer.analytics.quoting import (
    fit_hit_model,
    holdout_report,
    optimal_markup_bp,
    recommend_markup,
)
from bondpricer.datagen import generate_rfq_panel


@pytest.fixture(scope="module")
def panel():
    return generate_rfq_panel(seed=11, n_bonds=250, n_clients=60, n_rfq=20000)


def test_fixed_effects_recovers_truth_where_pooled_ols_is_biased(panel):
    x = np.log1p(panel.markup)
    fe = fit_fixed_effects(x, panel.size, panel.bond, panel.client, controls=np.column_stack(
        [panel.tier == 1, panel.tier == 2]).astype(float))  # fmt: skip
    naive = pooled_slope(x, panel.size)
    assert fe.ci95[0] < panel.true_elasticity < fe.ci95[1]
    # the confounder pushes the pooled slope far from the truth; FE must be much closer
    assert abs(naive - panel.true_elasticity) > 5.0 * abs(fe.elasticity - panel.true_elasticity)
    assert fe.n_clusters == 60


def test_fixed_effects_requires_within_variation():
    bond = np.repeat(np.arange(5), 4)
    x = np.log1p(np.repeat(np.linspace(0.001, 0.005, 5), 4))  # constant inside each bond
    with pytest.raises(ValueError, match="within-bond"):
        fit_fixed_effects(x, np.full(20, 1e6) * (1 + bond), bond, np.tile(np.arange(4), 5))


def test_bond_level_shifts_do_not_move_the_within_estimate():
    rng = np.random.default_rng(3)
    n = 4000
    bond = rng.integers(0, 40, n)
    cl = rng.integers(0, 20, n)
    x = rng.uniform(0, 0.01, n)
    base = -80.0 * x + rng.normal(0, 0.2, n)
    a = fit_fixed_effects(x, np.exp(base), bond, cl).elasticity
    shifted = fit_fixed_effects(x, np.exp(base + 3.0 * (bond % 7)), bond, cl).elasticity
    assert a == pytest.approx(shifted, rel=1e-9)


def test_t_quantiles_monotone():
    assert t975(1) > t975(10) > t975(60) > t975(500) == pytest.approx(1.96)


def test_logit_matches_saturated_model_on_two_groups():
    # intercept + one dummy fits two group proportions exactly
    x = np.column_stack([np.ones(300), np.r_[np.zeros(100), np.ones(200)]])
    y = np.r_[np.ones(60), np.zeros(40), np.ones(50), np.zeros(150)]
    fit = fit_logit(x, y, ["i", "g"], ridge=0.0)
    assert sigmoid(np.array([fit.coef[0]]))[0] == pytest.approx(0.6, abs=1e-9)
    assert sigmoid(np.array([fit.coef.sum()]))[0] == pytest.approx(0.25, abs=1e-9)


def test_logit_recovers_generating_coefficients():
    rng = np.random.default_rng(5)
    n = 40000
    x = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    true = np.array([-0.4, 1.2, -0.7])
    y = (rng.random(n) < sigmoid(x @ true)).astype(float)
    fit = fit_logit(x, y, ["i", "a", "b"])
    assert np.all(np.abs(fit.coef - true) < 4 * fit.std_err)


def test_hit_model_recovers_slope(panel):
    fit = fit_hit_model(panel)
    i = fit.index("markup_bp")
    assert abs(fit.coef[i] - panel.true_hit_slope_per_bp) < 4 * fit.std_err[i]


def test_optimal_markup_satisfies_first_order_condition(panel):
    fit = fit_hit_model(panel)
    m = optimal_markup_bp(fit, ln_size_mm=0.0, tier=0)
    assert m is not None
    b = fit.coef[fit.index("markup_bp")]
    p = sigmoid(np.array([fit.coef[0] + b * m]))[0]
    assert 1.0 + m * b * (1.0 - p) == pytest.approx(0.0, abs=1e-6)  # d/dm [m * P] = 0
    grid = np.linspace(0.01, 500, 200000)
    pr = grid * sigmoid(fit.coef[0] + b * grid)
    assert grid[np.argmax(pr)] == pytest.approx(m, abs=0.01)


def test_no_optimum_when_slope_not_negative():
    rng = np.random.default_rng(1)
    n = 3000
    m = rng.uniform(0, 100, n)
    y = (rng.random(n) < sigmoid(-0.5 + 0.02 * m)).astype(float)
    x = np.column_stack([np.ones(n), m, np.zeros(n), np.zeros(n), np.zeros(n)])
    fit = fit_logit(x, y, ["intercept", "markup_bp", "ln_size_mm", "tier_hedge_fund", "tier_bank"])
    assert optimal_markup_bp(fit, 0.0, 0) is None


def test_recommendation_quotes_with_ci_covering_truth(panel):
    rec = recommend_markup(panel, size=5e6, tier=0, n_boot=60, seed=1)
    assert rec.markup_bp is not None and rec.ci95_bp is not None
    assert rec.ci95_bp[0] <= rec.markup_bp <= rec.ci95_bp[1]
    # true optimum from the generating process at the same profile
    b = panel.true_hit_slope_per_bp
    grid = np.linspace(0.01, 500, 100000)
    base = 0.4 + 0.15 * np.log(5.0)
    true_opt = grid[np.argmax(grid * sigmoid(base + b * grid))]
    assert rec.ci95_bp[0] - 5 <= true_opt <= rec.ci95_bp[1] + 5


def test_recommendation_withheld_when_markup_is_irrelevant():
    base = generate_rfq_panel(seed=2, n_rfq=3000, true_hit_slope_per_bp=0.0)
    rec = recommend_markup(base, size=5e6, tier=0, n_boot=60, seed=0)
    assert rec.markup_bp is None and rec.reason.startswith("withheld")


def test_holdout_beats_base_rate_and_is_calibrated(panel):
    rep = holdout_report(panel, seed=0)
    assert rep.log_loss_model < rep.log_loss_base_rate
    assert rep.brier_model < rep.brier_base_rate
    assert rep.n_train + rep.n_test == len(panel.filled)
    # equal-count bins: predicted and observed rates agree within sampling noise
    for b in rep.calibration:
        se = np.sqrt(max(b.mean_predicted * (1 - b.mean_predicted), 1e-4) / b.n)
        assert abs(b.mean_predicted - b.observed_rate) < 4 * se


def test_calibration_and_log_loss_basic():
    p = np.array([0.1, 0.1, 0.9, 0.9])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    assert log_loss(p, y) == pytest.approx(-np.log(0.9))
    assert len(calibration_table(p, y, bins=2)) == 2


def test_generator_is_deterministic():
    a = generate_rfq_panel(seed=4, n_rfq=500)
    b = generate_rfq_panel(seed=4, n_rfq=500)
    assert np.array_equal(a.size, b.size) and np.array_equal(a.filled, b.filled)
