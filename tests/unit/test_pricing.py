"""Closed-form checks: the engine must agree with textbook formulas."""

from datetime import date

import pytest

from bondpricer.engine import Request, price_book
from bondpricer.instruments.fixed import AmortStep, CallStep, CouponStep
from conftest import make_ts


def one(ts, **req):
    r = price_book({ts.bond_id: ts}, [Request(ts.bond_id, **req)])[0]
    assert not r.error, r.error
    return r


def test_zero_coupon_closed_form():
    ts = make_ts(coupons=(CouponStep(from_date=date(2020, 1, 15), rate=0.0),))
    r = one(ts, settlement=date(2025, 1, 15), yield_=0.05)
    assert r.clean_price == pytest.approx(100 / (1.025) ** 10, rel=1e-12)
    assert r.accrued == 0.0


def test_par_bond_on_coupon_date():
    r = one(make_ts(), settlement=date(2024, 7, 15), yield_=0.06)
    assert r.clean_price == pytest.approx(100.0, abs=1e-9)


def test_annuity_formula():
    # 10y 6% semi-annual at 8%: PV = c*(1-v^n)/i + 100 v^n
    ts = make_ts()
    r = one(ts, settlement=date(2020, 1, 15), yield_=0.08)
    v, i, n = 1 / 1.04, 0.04, 20
    assert r.clean_price == pytest.approx(3 * (1 - v**n) / i + 100 * v**n, rel=1e-12)


def test_accrued_actual_actual_icma():
    # 45 days into a 181-day period (15 Jan -> 15 Jul 2024, leap year)
    r = one(make_ts(), settlement=date(2024, 3, 1), yield_=0.06)
    assert r.accrued == pytest.approx(
        3.0 * 46 / 182, rel=1e-12
    )  # 15 Jan -> 1 Mar = 46 days, period = 182 days


def test_accrued_zero_on_coupon_date_and_dirty_equals_clean():
    r = one(make_ts(), settlement=date(2025, 1, 15), yield_=0.07)
    assert r.accrued == 0.0 and r.dirty_price == r.clean_price


def test_short_stub_fractional_first_exponent():
    ts = make_ts(issue_date=date(2020, 3, 1))
    r = one(ts, settlement=date(2020, 3, 1), yield_=0.06)
    # Issued at par-equivalent yield with a short first coupon: price must be near 100 and accrued 0.
    assert r.accrued == 0.0 and 99.0 < r.clean_price < 101.0


def test_amortizing_bond_rebased_to_outstanding():
    ts = make_ts(amortization=(AmortStep(date=date(2025, 1, 15), fraction=0.5),))
    after = one(ts, settlement=date(2025, 1, 15), yield_=0.06)
    # After the 50% paydown the remaining 5 year bond is a plain 6% bond on the outstanding balance.
    plain = one(make_ts(issue_date=date(2025, 1, 15)), settlement=date(2025, 1, 15), yield_=0.06)
    assert after.clean_price == pytest.approx(plain.clean_price, rel=1e-12)


def test_call_price_to_worst():
    ts = make_ts(calls=(CallStep(date=date(2026, 1, 15), price=100.0),))
    low_y = one(ts, settlement=date(2024, 1, 15), yield_=0.03)  # premium bond: call is worse
    assert low_y.worst.startswith("CALL") and low_y.price_to_worst < low_y.clean_price
    high_y = one(ts, settlement=date(2024, 1, 15), yield_=0.09)  # discount bond: maturity is worse
    assert high_y.worst == "MATURITY" and high_y.price_to_worst == pytest.approx(high_y.clean_price)


def test_ytw_from_price_matches_worst_scenario():
    ts = make_ts(calls=(CallStep(date=date(2026, 1, 15), price=100.0),))
    px = one(ts, settlement=date(2024, 1, 15), yield_=0.03)
    back = one(ts, settlement=date(2024, 1, 15), clean_price=px.price_to_worst)
    assert back.ytw == pytest.approx(0.03, abs=1e-10) and back.worst.startswith("CALL")


def test_redemption_premium():
    base = one(make_ts(), settlement=date(2020, 1, 15), yield_=0.06)
    prem = one(make_ts(redemption_price=105.0), settlement=date(2020, 1, 15), yield_=0.06)
    assert prem.clean_price == pytest.approx(base.clean_price + 5 / 1.03**20, rel=1e-12)
