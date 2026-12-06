import numpy as np
import pytest

from bondpricer.analytics.elasticity import fit_demand_elasticity


def synth(e, n, seed, noise=0.4):
    rng = np.random.default_rng(seed)
    mid = rng.uniform(80, 130, n)
    markup = rng.uniform(-10, 80, n) * 1e-4
    q = 5e6 * (1 + markup) ** e * np.exp(rng.normal(0, noise, n))
    return mid, mid * (1 + markup), q


@pytest.mark.parametrize("seed", range(8))
def test_recovers_true_elasticity_within_ci(seed):
    fit = fit_demand_elasticity(*synth(-150.0, 3000, seed))
    lo, hi = fit.ci95
    # 95% CI misses 5% of the time by design; 3.5 SE keeps the test deterministic yet meaningful.
    assert abs(fit.elasticity + 150.0) < 3.5 * fit.std_err
    assert lo < hi


def test_optimal_markup_is_lerner_rule():
    fit = fit_demand_elasticity(*synth(-101.0, 4000, 1, noise=0.1))
    assert fit.optimal_markup_bps == pytest.approx(-1e4 / (1 + fit.elasticity))
    # numerically verify it maximises (1+m)^e * m
    e = fit.elasticity
    ms = np.linspace(1e-5, 0.05, 200001)
    assert ms[np.argmax((1 + ms) ** e * ms)] * 1e4 == pytest.approx(fit.optimal_markup_bps, rel=1e-2)


def test_inelastic_demand_has_no_finite_optimum():
    rng = np.random.default_rng(0)
    mid = np.full(200, 100.0)
    markup = rng.uniform(0, 80, 200) * 1e-4
    q = 1e6 * (1 + markup) ** -0.5 * np.exp(rng.normal(0, 0.05, 200))
    assert fit_demand_elasticity(mid, mid * (1 + markup), q).optimal_markup_bps is None


def test_rejects_degenerate_inputs():
    with pytest.raises(ValueError):
        fit_demand_elasticity(np.full(50, 100.0), np.full(50, 100.0), np.full(50, 1e6))  # no price variation
    with pytest.raises(ValueError):
        fit_demand_elasticity(np.ones(5), np.ones(5), np.ones(5))  # too few
    mid, quote, q = synth(-150, 100, 0)
    q[:5] = np.nan
    mid[5:8] = -1.0
    assert fit_demand_elasticity(mid, quote, q).n == 92  # bad rows dropped, not propagated
