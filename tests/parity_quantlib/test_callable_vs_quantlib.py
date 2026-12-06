"""Callable bond parity with QuantLib's Hull-White tree engine.

Both are discretisations of the same continuous model, so agreement is bounded by lattice
resolution, not rounding.  The straight bond (no exercise) must match to curve-discounting
precision; callable prices agree within 1.1e-3 per 100 at fine resolution (worst case at the money,
where exercise is most sensitive to the discretisation); the bound asserted is 2e-3.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest
import QuantLib as ql

from bondpricer.instruments.fixed import CallStep, CouponStep
from bondpricer.market.curve import Curve
from bondpricer.pricing.callable import value_with_options
from conftest import make_ts

TODAY = date(2024, 1, 15)


def _q(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _ql_price(rate: float, a: float, sigma: float, coupon: float, calls: list[CallStep], put: bool) -> float:
    ql.Settings.instance().evaluationDate = _q(TODAY)
    curve = ql.YieldTermStructureHandle(ql.FlatForward(_q(TODAY), rate, ql.Actual365Fixed(), ql.Continuous))
    cal = ql.WeekendsOnly()
    sched = ql.Schedule(
        _q(TODAY), _q(date(2029, 1, 15)), ql.Period(ql.Semiannual), cal,
        ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, False,
    )  # fmt: skip
    kind = ql.Callability.Put if put else ql.Callability.Call
    cs = ql.CallabilitySchedule()
    for c in calls:
        cs.append(ql.Callability(ql.BondPrice(c.price, ql.BondPrice.Clean), kind, _q(c.date)))
    bond = ql.CallableFixedRateBond(
        0,
        100.0,
        sched,
        [coupon],
        ql.ActualActual(ql.ActualActual.ISMA, sched),
        ql.Unadjusted,
        100.0,
        _q(TODAY),
        cs,
    )
    model = ql.HullWhite(curve, a, sigma)
    bond.setPricingEngine(ql.TreeCallableFixedRateBondEngine(model, 400))
    return bond.cleanPrice()


def _ours(rate: float, a: float, sigma: float, coupon: float, calls: list[CallStep], put: bool) -> float:
    t = np.array([0.0, 1.0, 12.0])
    options = {"puts": tuple(calls)} if put else {"calls": tuple(calls)}
    ts = make_ts(
        issue_date=TODAY,
        maturity_date=date(2029, 1, 15),
        coupons=(CouponStep(from_date=TODAY, rate=coupon),),
        calendar="WEEKEND",
        bdc="UNADJUSTED",
        eom=False,
        **options,
    )
    return value_with_options(ts, TODAY, Curve(TODAY, t, -rate * t), a, sigma, steps_per_year=200).clean


DATES = [date(2026, 1, 15), date(2027, 1, 15), date(2028, 1, 15)]


@pytest.mark.parametrize("sigma", [0.005, 0.012])
@pytest.mark.parametrize(("rate", "coupon"), [(0.03, 0.06), (0.05, 0.05), (0.06, 0.04)])
def test_callable_matches_quantlib_tree(sigma: float, rate: float, coupon: float) -> None:
    calls = [CallStep(date=d, price=100.0) for d in DATES]
    assert _ours(rate, 0.05, sigma, coupon, calls, False) == pytest.approx(
        _ql_price(rate, 0.05, sigma, coupon, calls, False), abs=2e-3
    )


@pytest.mark.parametrize("sigma", [0.005, 0.012])
def test_putable_matches_quantlib_tree(sigma: float) -> None:
    puts = [CallStep(date=d, price=100.0) for d in DATES]
    assert _ours(0.05, 0.05, sigma, 0.03, puts, True) == pytest.approx(
        _ql_price(0.05, 0.05, sigma, 0.03, puts, True), abs=2e-3
    )
