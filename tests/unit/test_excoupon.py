from datetime import date

import pytest

from bondpricer.conventions.calendars import get_calendar
from bondpricer.engine import Request, price_book
from bondpricer.errors import ScheduleError
from bondpricer.instruments.schedule import build_schedule
from conftest import make_ts


def px(ts, settle, y=0.05):
    r = price_book({ts.bond_id: ts}, [Request(ts.bond_id, settle, yield_=y)])[0]
    assert not r.error, r.error
    return r


def test_ex_date_is_n_business_days_before_pay_date():
    ts = make_ts(ex_coupon_days=7, calendar="TARGET")
    pay = build_schedule(ts).periods[7].pay
    ex = get_calendar("TARGET").advance_business_days(pay, -7)
    assert ex < pay


def test_accrued_negative_inside_ex_period_and_coupon_excluded():
    ts = make_ts(ex_coupon_days=7, calendar="TARGET", day_count="ACT_ACT_ICMA")
    plain = make_ts(calendar="TARGET")
    # 15 Jan 2024 .. 15 Jul 2024; 12 Jul 2024 is inside a 7 business day ex window.
    settle = date(2024, 7, 12)
    ex, cum = px(ts, settle), px(plain, settle)
    assert ex.accrued < 0 < cum.accrued
    # remaining accrual = coupon * 3 days / 182 days
    assert ex.accrued == pytest.approx(-3.0 * 3 / 182, rel=1e-12)
    # ex dirty price = cum dirty price minus the PV of the live coupon at the same yield
    w = 3 / 182  # exponent = freq * (3/182/freq)
    assert cum.dirty_price - ex.dirty_price == pytest.approx(3.0 / 1.025**w, rel=1e-10)


def test_before_ex_date_behaves_like_cum_coupon():
    ts = make_ts(ex_coupon_days=7, calendar="TARGET")
    plain = make_ts(calendar="TARGET")
    s = date(2024, 6, 1)
    assert px(ts, s).dirty_price == px(plain, s).dirty_price
    assert px(ts, s).accrued == px(plain, s).accrued


def test_clean_price_continuity_across_ex_date():
    # Clean price should move smoothly (only by one day of carry), not jump by a coupon.
    ts = make_ts(ex_coupon_days=7, calendar="TARGET")
    a, b = px(ts, date(2024, 7, 3)), px(ts, date(2024, 7, 4))
    assert abs(a.clean_price - b.clean_price) < 0.05


def test_ex_window_longer_than_period_is_rejected():
    ts = make_ts(frequency=12, ex_coupon_days=30, calendar="TARGET")
    with pytest.raises(ScheduleError):
        build_schedule(ts)
