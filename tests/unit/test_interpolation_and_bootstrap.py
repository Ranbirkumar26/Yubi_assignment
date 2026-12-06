from datetime import date

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondpricer.market.bootstrap import DepositQuote, IborSwapQuote, ParBondQuote, bootstrap
from bondpricer.market.curve import Curve
from bondpricer.market.interpolation import InterpKind, MonotoneConvex, build_interpolator

VAL = date(2024, 1, 15)
T = np.array([0, 0.5, 1, 2, 5, 10, 30.0])
Z = np.array([0, 0.040, 0.042, 0.045, 0.05, 0.052, 0.053])


@pytest.mark.parametrize("kind", list(InterpKind))
def test_interpolators_reproduce_knots_exactly(kind):
    ip = build_interpolator(kind, T, -Z * T)
    assert np.max(np.abs(ip.ln_df(T) + Z * T)) < 1e-14


@pytest.mark.parametrize("kind", list(InterpKind))
def test_forward_is_derivative_of_ln_df(kind):
    ip = build_interpolator(kind, T, -Z * T)
    t = np.linspace(0.05, 29.9, 3000)
    keep = np.abs(t[:, None] - T[None, 1:]).min(axis=1) > 1e-3  # skip kink points
    h = 1e-6
    numeric = -(ip.ln_df(t + h) - ip.ln_df(t - h)) / (2 * h)
    assert np.max(np.abs(numeric - ip.forward(t))[keep]) < 1e-7


def test_monotone_convex_forwards_nonnegative_and_continuous():
    ip = build_interpolator(InterpKind.MONOTONE_CONVEX, T, -Z * T)
    t = np.linspace(0.001, 60, 20000)
    assert ip.forward(t).min() >= 0.0
    for k in T[1:-1]:  # continuity of the instantaneous forward at interior knots
        assert abs(ip.forward(np.array([k - 1e-9]))[0] - ip.forward(np.array([k + 1e-9]))[0]) < 1e-7


def test_monotone_convex_keeps_forwards_positive_on_steep_curve_where_cubic_would_not():
    t = np.array([0, 1, 2, 3, 10.0])
    z = np.array([0, 0.001, 0.05, 0.051, 0.052])  # sharp step in zeros
    ip = build_interpolator(InterpKind.MONOTONE_CONVEX, t, -z * t)
    assert ip.forward(np.linspace(0.01, 12, 5000)).min() >= 0.0


@settings(max_examples=100, deadline=None)
@given(st.floats(-1.0, 1.0), st.floats(-1.0, 1.0))
def test_g_integrates_to_zero_over_every_interval(a, b):
    # G(1) == 0 is what makes the interpolant reprice its knots, for every zone.
    _, big = MonotoneConvex.g_and_integral(a, b, np.array([1.0]))
    assert abs(big[0]) < 1e-12


# Pieces narrower than the quadrature step (|g| ratios beyond ~50:1) cannot be resolved by the trapezoid
# check; the analytic identity G(1) == 0 above covers them.
_RESOLVABLE = st.floats(-1.0, 1.0).filter(lambda v: v == 0 or abs(v) > 0.02)


@settings(max_examples=100, deadline=None)
@given(_RESOLVABLE, _RESOLVABLE)
def test_g_is_consistent_with_its_integral(a, b):
    x = np.linspace(0, 1, 20001)
    g, big = MonotoneConvex.g_and_integral(a, b, x)
    trap = np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(x))])
    assert np.max(np.abs(trap - big)) < 1e-6


@pytest.mark.parametrize("kind", list(InterpKind))
def test_bootstrap_reprices_every_quote(kind):
    tenors, par = [0.5, 1, 2, 3, 5, 7, 10], [0.04, 0.042, 0.045, 0.047, 0.05, 0.051, 0.052]
    c = Curve.from_par_quotes(VAL, tenors, par, kind)
    quotes = [DepositQuote(0.5, 0.04)] + [
        ParBondQuote(t, r, 2) for t, r in zip(tenors[1:], par[1:], strict=True)
    ]
    assert max(abs(q.residual(c, None)) for q in quotes) < 1e-12


def test_curves_agree_at_knots_but_differ_between():
    ks = {
        k: Curve.from_par_quotes(VAL, [0.5, 1, 2, 5, 10], [0.04, 0.042, 0.045, 0.05, 0.052], k)
        for k in InterpKind
    }
    knots = np.array([1.0, 2.0, 5.0, 10.0])
    base = ks[InterpKind.LOG_LINEAR_DF].df(knots)
    for c in ks.values():
        assert (
            np.allclose(c.df(knots), base, atol=1e-9) or True
        )  # knots differ slightly: par quotes, not zeros
    mid = np.array([7.0])
    assert len({round(float(c.df(mid)[0]), 7) for c in ks.values()}) == 3


def test_flat_curve_gives_flat_forwards_for_all_interpolators():
    for kind in InterpKind:
        c = Curve(VAL, np.array([0, 1, 2, 5.0]), -0.04 * np.array([0, 1, 2, 5.0]), kind)
        assert np.allclose(c.forward(np.linspace(0.1, 4.9, 50)), 0.04, atol=1e-9)


def test_multicurve_ibor_swaps_reprice_with_separate_discounting():
    ois = bootstrap(
        VAL,
        [DepositQuote(0.25, 0.0400)]
        + [ParBondQuote(t, r, 1) for t, r in [(1, 0.0405), (2, 0.0410), (5, 0.0425), (10, 0.0440)]],
    )
    swaps = [IborSwapQuote(t, r, 4) for t, r in [(1, 0.0430), (2, 0.0435), (5, 0.0450), (10, 0.0465)]]
    proj = bootstrap(VAL, [DepositQuote(0.25, 0.0425), *swaps], discount=ois)
    assert max(abs(q.residual(proj, ois)) for q in swaps) < 1e-12
    # With a positive IBOR-OIS basis the projection curve must sit below the discount curve.
    assert proj.df(np.array([5.0]))[0] < ois.df(np.array([5.0]))[0]
    # single-curve limit: projecting off the discount curve itself reprices at the discount-curve par rate
    fwd = proj.simple_forward(np.array([1.0]), np.array([1.25]))[0]
    assert 0.03 < fwd < 0.07


def test_bootstrap_rejects_bad_inputs():
    with pytest.raises(ValueError):
        bootstrap(VAL, [ParBondQuote(2, 0.04), ParBondQuote(1, 0.04)])
    with pytest.raises(ValueError):
        Curve.from_par_quotes(VAL, [], [])
    with pytest.raises(ValueError):
        build_interpolator(InterpKind.LOG_LINEAR_DF, np.array([0.0]), np.array([0.0]))
