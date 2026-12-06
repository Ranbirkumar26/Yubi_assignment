"""Hull-White lattice and callable/putable bond invariants."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from bondpricer.errors import ConvergenceError
from bondpricer.instruments.fixed import CallStep
from bondpricer.instruments.schedule import build_schedule
from bondpricer.market.curve import Curve
from bondpricer.pricing.callable import effective_measures, solve_oas, value_with_options
from bondpricer.pricing.hullwhite import Lattice, time_grid
from bondpricer.pricing.kernel import build_scenarios
from bondpricer.pricing.zspread import curve_pv
from conftest import make_ts

TODAY = date(2024, 1, 15)
A, SIGMA = 0.05, 0.01


def curve(rate: float = 0.04, slope: float = 0.0) -> Curve:
    t = np.array([0.0, 1.0, 5.0, 12.0])
    z = rate + slope * t
    return Curve(TODAY, t, -z * t)


def bond(calls=(), puts=(), coupon: float = 0.05, **kw):
    from bondpricer.instruments.fixed import CouponStep

    return make_ts(
        issue_date=TODAY,
        maturity_date=date(2029, 1, 15),
        coupons=(CouponStep(from_date=TODAY, rate=coupon),),
        calendar="WEEKEND",
        bdc="UNADJUSTED",
        eom=False,
        calls=tuple(calls),
        puts=tuple(puts),
        **kw,
    )


CALLS = [CallStep(date=date(2026, 1, 15), price=100.0), CallStep(date=date(2027, 1, 15), price=100.0)]
PUTS = [CallStep(date=date(2026, 1, 15), price=100.0), CallStep(date=date(2027, 1, 15), price=100.0)]


@pytest.mark.parametrize("a", [0.0, 0.03, 0.2])
@pytest.mark.parametrize("c", [curve(), curve(0.02, 0.004)])
def test_lattice_reprices_every_discount_bond_to_the_curve(a: float, c: Curve) -> None:
    times, idx = time_grid([0.5, 1.0, 2.5, 6.0], 24)
    lat = Lattice.build(times, a, 0.012)
    alpha = lat.calibrate(c.df)
    for t, i in idx.items():
        assert lat.price(alpha, {i: 1.0}) == pytest.approx(float(c.df(np.array([t]))[0]), abs=1e-12)


def test_straight_bond_on_lattice_equals_curve_pv() -> None:
    ts = bond()
    v = value_with_options(ts, TODAY, curve(0.03, 0.002), A, SIGMA)
    sc = build_scenarios(ts, build_schedule(ts), TODAY)[0]
    assert v.straight_dirty == pytest.approx(
        curve_pv(sc.cash, sc.pay_dates, TODAY, curve(0.03, 0.002)), abs=1e-9
    )


def test_callable_below_straight_below_putable() -> None:
    c = curve(0.035)
    straight = value_with_options(bond(), TODAY, c, A, SIGMA).dirty
    call = value_with_options(bond(calls=CALLS), TODAY, c, A, SIGMA).dirty
    put = value_with_options(bond(puts=PUTS, coupon=0.03), TODAY, c, A, SIGMA)
    assert call < straight
    assert put.dirty > put.straight_dirty > 0
    assert put.option_value > 0 > value_with_options(bond(calls=CALLS), TODAY, c, A, SIGMA).option_value


def test_call_value_increases_with_volatility_and_vanishes_when_deep_out_of_the_money() -> None:
    c = curve(0.04)
    vals = [value_with_options(bond(calls=CALLS), TODAY, c, A, s).option_value for s in (0.002, 0.01, 0.02)]
    assert vals[0] > vals[1] > vals[2]  # more negative means a more valuable call
    cheap = bond(calls=[CallStep(date=date(2026, 1, 15), price=200.0)])
    assert abs(value_with_options(cheap, TODAY, c, A, SIGMA).option_value) < 1e-6


def test_zero_vol_limit_matches_deterministic_exercise() -> None:
    """As sigma -> 0 rates follow the forward curve, so exercise is a backward recursion on the curve."""
    ts = bond(calls=CALLS, coupon=0.06)
    c = curve(0.04)
    sched = build_schedule(ts)
    sc = build_scenarios(ts, sched, TODAY)[0]
    pay = dict(zip(sc.pay_dates, sc.cash, strict=True))
    call_dates = {x.date for x in CALLS}
    dates = sorted(pay)
    value, nxt = 0.0, None
    for d in reversed(dates):
        t = c.year_fraction(d)
        if nxt is None:
            value = pay[d]
        else:
            tn = c.year_fraction(nxt)
            cont = value * float(c.df(np.array([tn]))[0] / c.df(np.array([t]))[0])
            if d in call_dates:
                cont = min(cont, 100.0)
            value = cont + pay[d]
        nxt = d
    expected = value * float(c.df(np.array([c.year_fraction(dates[0])]))[0])
    got = value_with_options(ts, TODAY, c, 0.0, 1e-7, steps_per_year=24).dirty
    assert got == pytest.approx(expected, abs=2e-4)


def test_oas_round_trip_and_equals_z_spread_when_no_options() -> None:
    c = curve(0.04)
    ts = bond(calls=CALLS, coupon=0.06)
    target = value_with_options(ts, TODAY, c, A, SIGMA, oas=0.0125).clean
    assert solve_oas(ts, TODAY, target, c, A, SIGMA) == pytest.approx(0.0125, abs=1e-10)
    plain = bond()
    p = value_with_options(plain, TODAY, c, A, SIGMA, oas=0.02).clean
    assert solve_oas(plain, TODAY, p, c, A, SIGMA) == pytest.approx(0.02, abs=1e-10)


def test_call_option_cost_makes_oas_below_z_spread() -> None:
    """The same market price on a callable implies a lower OAS than the Z-spread of its cash flows."""
    c = curve(0.04)
    ts = bond(calls=CALLS, coupon=0.07)
    price = value_with_options(ts, TODAY, c, A, SIGMA, oas=0.01).clean
    straight_z = solve_oas(bond(coupon=0.07), TODAY, price, c, A, SIGMA)
    assert solve_oas(ts, TODAY, price, c, A, SIGMA) < straight_z


def test_oas_rejects_unattainable_price() -> None:
    with pytest.raises(ConvergenceError):
        solve_oas(bond(), TODAY, 1000.0, curve(), A, SIGMA)


def test_effective_duration_of_callable_is_below_straight_when_call_is_in_the_money() -> None:
    c = curve(0.02)
    hi = bond(calls=CALLS, coupon=0.08)
    d_call = effective_measures(hi, TODAY, c, A, SIGMA, 0.0).duration
    d_str = effective_measures(bond(coupon=0.08), TODAY, c, A, SIGMA, 0.0).duration
    assert 0 < d_call < d_str
    # negative convexity: price/yield curve of an in-the-money callable bends the wrong way
    assert (
        effective_measures(hi, TODAY, c, A, SIGMA, 0.0).convexity
        < effective_measures(bond(coupon=0.08), TODAY, c, A, SIGMA, 0.0).convexity
    )


def test_amortising_callable_prices_below_the_amortising_straight() -> None:
    from bondpricer.instruments.fixed import AmortStep

    ts = bond(calls=CALLS, coupon=0.06, amortization=(AmortStep(date=date(2025, 1, 15), fraction=0.3),))
    v = value_with_options(ts, TODAY, curve(0.03), A, SIGMA)
    assert v.dirty < v.straight_dirty
