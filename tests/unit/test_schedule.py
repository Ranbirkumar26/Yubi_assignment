from datetime import date

import pytest

from bondpricer.conventions.calendars import BusinessDayConvention as B
from bondpricer.conventions.calendars import get_calendar
from bondpricer.errors import ScheduleError
from bondpricer.instruments.fixed import AmortStep, CallStep, StubType
from bondpricer.instruments.schedule import add_months, build_schedule
from conftest import make_ts


def test_regular_schedule_dates_and_count():
    s = build_schedule(make_ts())
    assert len(s.periods) == 20
    assert s.periods[0].start == date(2020, 1, 15) and s.periods[-1].end == date(2030, 1, 15)
    assert all(a.end == b.start for a, b in zip(s.periods, s.periods[1:], strict=False))


def test_short_first_stub():
    s = build_schedule(make_ts(issue_date=date(2020, 3, 1)))
    assert s.periods[0].start == date(2020, 3, 1) and s.periods[0].end == date(2020, 7, 15)


def test_long_first_stub_swallows_one_regular_period():
    short = build_schedule(make_ts(issue_date=date(2020, 3, 1)))
    long_ = build_schedule(make_ts(issue_date=date(2020, 3, 1), first_stub=StubType.LONG))
    assert len(long_.periods) == len(short.periods) - 1
    assert long_.periods[0].end == date(2021, 1, 15)


def test_eom_rule_keeps_month_ends():
    ts = make_ts(issue_date=date(2020, 2, 29), maturity_date=date(2022, 2, 28), eom=True)
    ends = [p.end for p in build_schedule(ts).periods]
    assert ends == [date(2020, 8, 31), date(2021, 2, 28), date(2021, 8, 31), date(2022, 2, 28)]
    no_eom = [
        p.end
        for p in build_schedule(
            make_ts(issue_date=date(2020, 2, 29), maturity_date=date(2022, 2, 28), eom=False)
        ).periods
    ]
    assert no_eom[0] == date(2020, 8, 28)


def test_no_month_end_drift():
    assert add_months(date(2024, 8, 31), -6, eom=False) == date(2024, 2, 29)
    assert add_months(date(2024, 8, 31), -12, eom=False) == date(2023, 8, 31)


def test_weekend_maturity_rolls_pay_date_only():
    ts = make_ts(maturity_date=date(2030, 1, 19))  # Saturday
    last = build_schedule(ts).periods[-1]
    assert last.end == date(2030, 1, 19) and last.pay == date(2030, 1, 21)


def test_modified_following_does_not_cross_month():
    cal = get_calendar("WEEKEND")
    assert cal.adjust(date(2021, 1, 30), B.MODIFIED_FOLLOWING) == date(2021, 1, 29)
    assert cal.adjust(date(2021, 1, 30), B.FOLLOWING) == date(2021, 2, 1)
    assert cal.adjust(date(2021, 1, 30), B.PRECEDING) == date(2021, 1, 29)


def test_fixed_holiday_calendar():
    cal = get_calendar("IN_SAMPLE")
    assert cal.adjust(date(2025, 8, 15), B.FOLLOWING) == date(2025, 8, 18)  # Fri holiday -> Mon


def test_amortization_must_hit_period_end():
    ts = make_ts(amortization=(AmortStep(date=date(2025, 3, 3), fraction=0.2),))
    with pytest.raises(ScheduleError):
        build_schedule(ts)


def test_call_must_hit_period_end():
    with pytest.raises(ScheduleError):
        build_schedule(make_ts(calls=(CallStep(date=date(2025, 3, 3), price=101),)))


def test_amortization_principal_sums_to_face():
    ts = make_ts(
        amortization=(
            AmortStep(date=date(2025, 1, 15), fraction=0.25),
            AmortStep(date=date(2027, 7, 15), fraction=0.35),
        )
    )
    s = build_schedule(ts)
    assert sum(p.amort for p in s.periods) == pytest.approx(1.0, abs=1e-15)
    assert s.periods[-1].amort == pytest.approx(0.4)
