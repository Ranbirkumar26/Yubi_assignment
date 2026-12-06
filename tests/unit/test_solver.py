from datetime import date

import pytest

from bondpricer import reference
from bondpricer.engine import Request, price_book
from bondpricer.instruments.fixed import CouponStep
from bondpricer.instruments.schedule import build_schedule
from bondpricer.pricing.kernel import build_scenarios
from conftest import make_ts


def solve(ts, price, settle):
    r = price_book({ts.bond_id: ts}, [Request(ts.bond_id, settle, clean_price=price)])[0]
    return r


@pytest.mark.parametrize("price", [20.0, 60.0, 100.0, 140.0, 250.0])
def test_converges_and_matches_independent_bisection(price):
    ts = make_ts()
    r = solve(ts, price, date(2024, 5, 3))
    assert not r.error
    sc = build_scenarios(ts, build_schedule(ts), date(2024, 5, 3))[0]
    ref = reference.solve_yield_bisect(price + sc.accrued, sc.freq, sc.expo.tolist(), sc.cash.tolist())
    assert r.ytm == pytest.approx(ref, abs=1e-12)


def test_negative_yield_supported():
    ts = make_ts(coupons=(CouponStep(from_date=date(2020, 1, 15), rate=0.01),))
    r = solve(ts, 112.0, date(2024, 1, 15))
    assert not r.error and r.ytm < 0


def test_unattainable_price_reports_error_not_garbage():
    ts = make_ts()
    assert solve(ts, 1e-12, date(2024, 1, 15)).error
    assert solve(ts, 1e12, date(2024, 1, 15)).error


def test_extreme_tenor_monthly_100y():
    ts = make_ts(maturity_date=date(2119, 1, 15), frequency=12)
    r = solve(ts, 95.0, date(2020, 1, 15))
    assert not r.error and 0.0 < r.ytm < 0.2


def test_feb29_maturity_and_weekend():
    ts = make_ts(issue_date=date(2020, 2, 29), maturity_date=date(2032, 2, 29), eom=True)
    r = solve(ts, 99.0, date(2024, 2, 29))
    assert not r.error
