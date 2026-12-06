import json
from datetime import date

import pytest

from bondpricer.conventions.calendars import (
    BusinessDayConvention as B,
)
from bondpricer.conventions.calendars import (
    Calendar,
    FixedDate,
    Observance,
    easter_sunday,
    get_calendar,
    load_calendar_file,
)
from bondpricer.errors import ScheduleError


@pytest.mark.parametrize(
    ("year", "expected"),
    [
        (2000, date(2000, 4, 23)),
        (2019, date(2019, 4, 21)),
        (2024, date(2024, 3, 31)),
        (2025, date(2025, 4, 20)),
    ],
)
def test_easter_known_dates(year, expected):
    assert easter_sunday(year) == expected


def test_target_good_friday_and_easter_monday_closed():
    cal = get_calendar("TARGET")
    assert not cal.is_business_day(date(2025, 4, 18)) and not cal.is_business_day(date(2025, 4, 21))
    assert not cal.is_business_day(date(2024, 12, 26))
    assert cal.is_business_day(date(2024, 12, 27))


def test_us_new_year_saturday_not_observed_on_friday():
    cal = get_calendar("US_GOVT")
    # 1 Jan 2022 was a Saturday: Friday 31 Dec 2021 stays open for Treasuries.
    assert cal.is_business_day(date(2021, 12, 31))
    # 1 Jan 2023 was a Sunday: observed Monday 2 Jan.
    assert not cal.is_business_day(date(2023, 1, 2))


def test_us_good_friday_on_first_friday_of_april_is_open():
    cal = get_calendar("US_GOVT")
    assert cal.is_business_day(date(2026, 4, 3)) and not cal.is_business_day(date(2024, 3, 29))


def test_nearest_weekday_observance_across_year_end():
    cal = Calendar("T", rules=(FixedDate(1, 1, Observance.NEAREST_WEEKDAY),))
    assert not cal.is_business_day(date(2021, 12, 31))  # 1 Jan 2022 is Saturday -> Friday before


def test_advance_business_days_skips_weekends_and_holidays():
    cal = get_calendar("TARGET")
    assert cal.advance_business_days(date(2025, 4, 17), 1) == date(2025, 4, 22)  # skips Good Fri, Easter Mon
    assert cal.advance_business_days(date(2025, 4, 22), -2) == date(2025, 4, 16)


def test_adjust_conventions_on_target():
    cal = get_calendar("TARGET")
    d = date(2025, 4, 18)  # Good Friday
    assert cal.adjust(d, B.FOLLOWING) == date(2025, 4, 22)
    assert cal.adjust(d, B.PRECEDING) == date(2025, 4, 17)
    assert cal.adjust(d, B.UNADJUSTED) == d


def test_data_calendar_refuses_uncovered_years():
    cal = get_calendar("IN_NSE_SETTLEMENT_2025")
    assert not cal.is_business_day(date(2025, 8, 15))
    with pytest.raises(ScheduleError, match="only covers"):
        cal.is_business_day(date(2026, 1, 5))


def test_calendar_file_rejects_out_of_coverage_dates(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"name": "X", "coverage": [2025, 2025], "holidays": ["2026-01-01"]}))
    with pytest.raises(ScheduleError):
        load_calendar_file(str(f))


def test_all_holiday_calendar_fails_loudly():
    hols = frozenset(date.fromordinal(date(2025, 1, 1).toordinal() + i) for i in range(365))
    cal = Calendar("ALL", holidays=hols, coverage=(2025, 2025))
    with pytest.raises(ScheduleError):
        cal.adjust(date(2025, 3, 3), B.FOLLOWING)
