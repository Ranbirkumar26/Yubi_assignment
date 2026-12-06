"""Holiday-set parity with QuantLib over a long window, for the rule-based calendars."""

from datetime import date, timedelta

import pytest
import QuantLib as ql

from bondpricer.conventions.calendars import get_calendar

CASES = [
    ("TARGET", lambda: ql.TARGET()),
    ("US_GOVT", lambda: ql.UnitedStates(ql.UnitedStates.GovernmentBond)),
]


def _days(lo: int, hi: int):
    d = date(lo, 1, 1)
    while d.year <= hi:
        yield d
        d += timedelta(days=1)


@pytest.mark.parametrize(("name", "factory"), CASES)
def test_business_day_set_matches_quantlib(name, factory):
    cal, qcal = get_calendar(name), factory()
    diffs = [
        d
        for d in _days(2000, 2045)
        if cal.is_business_day(d) != qcal.isBusinessDay(ql.Date(d.day, d.month, d.year))
    ]
    assert not diffs, f"{name}: {len(diffs)} mismatches, first {diffs[:8]}"
