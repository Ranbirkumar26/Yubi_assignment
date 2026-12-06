"""Business-day calendars: a small holiday-rule engine plus data-file calendars.

Design:
* Rule based where the holiday is a rule (fixed date with observance, nth
  weekday, Easter offset), so TARGET and the US government-bond calendar are
  valid for any year without a year table.
* Data based where it is not (Indian settlement holidays are announced
  yearly).  Data calendars carry an explicit coverage window and refuse to
  answer outside it: silently treating an uncovered year as "no holidays"
  would misprice settlement and payment dates.
* Rolling is bounded so a degenerate calendar fails loudly instead of looping.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum
from functools import lru_cache
from importlib import resources
from typing import Union

from bondpricer.errors import ScheduleError


class BusinessDayConvention(StrEnum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class Observance(StrEnum):
    NONE = "NONE"
    NEAREST_WEEKDAY = "NEAREST_WEEKDAY"  # Saturday -> Friday, Sunday -> Monday
    SUNDAY_TO_MONDAY = "SUNDAY_TO_MONDAY"  # Saturday is not observed (US New Year)


@dataclass(frozen=True)
class FixedDate:
    month: int
    day: int
    observance: Observance = Observance.NONE
    from_year: int | None = None
    to_year: int | None = None


@dataclass(frozen=True)
class NthWeekday:
    month: int
    weekday: int  # Monday = 0
    n: int  # 1..4, or -1 for the last occurrence
    from_year: int | None = None
    to_year: int | None = None


@dataclass(frozen=True)
class EasterOffset:
    days: int  # -2 Good Friday, +1 Easter Monday
    from_year: int | None = None
    to_year: int | None = None
    # US bond-market convention: Good Friday on the 1st to 7th of a month coincides with the
    # employment report and the market stays open.
    open_if_day_at_most: int | None = None


HolidayRule = Union[FixedDate, NthWeekday, EasterOffset]  # noqa: UP007  (alias used at runtime)


def easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm (Meeus/Jones/Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    el = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * el) // 451
    month = (h + el - 7 * m + 114) // 31
    day = ((h + el - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _in_window(year: int, lo: int | None, hi: int | None) -> bool:
    return (lo is None or year >= lo) and (hi is None or year <= hi)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    if n > 0:
        first = date(year, month, 1)
        offset = (weekday - first.weekday()) % 7
        return first + timedelta(days=offset + 7 * (n - 1))
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(d: date, how: Observance) -> date:
    if how is Observance.NONE:
        return d
    if d.weekday() == 5 and how is Observance.NEAREST_WEEKDAY:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _rule_dates(rule: HolidayRule, year: int) -> list[date]:
    if isinstance(rule, FixedDate):
        if not _in_window(year, rule.from_year, rule.to_year):
            return []
        return [_observed(date(year, rule.month, rule.day), rule.observance)]
    if isinstance(rule, NthWeekday):
        if not _in_window(year, rule.from_year, rule.to_year):
            return []
        return [_nth_weekday(year, rule.month, rule.weekday, rule.n)]
    if not _in_window(year, rule.from_year, rule.to_year):
        return []
    d = easter_sunday(year) + timedelta(days=rule.days)
    if rule.open_if_day_at_most is not None and d.day <= rule.open_if_day_at_most:
        return []
    return [d]


@dataclass(frozen=True)
class Calendar:
    name: str
    weekend: frozenset[int] = frozenset({5, 6})  # Monday = 0
    rules: tuple[HolidayRule, ...] = ()
    holidays: frozenset[date] = field(default_factory=frozenset)
    coverage: tuple[int, int] | None = None  # inclusive year window for data calendars

    def is_business_day(self, d: date) -> bool:
        if self.coverage is not None and not (self.coverage[0] <= d.year <= self.coverage[1]):
            raise ScheduleError(
                f"calendar {self.name} only covers {self.coverage[0]}-{self.coverage[1]}, asked for {d}"
            )
        if d.weekday() in self.weekend:
            return False
        return d not in _year_holidays(self, d.year)

    def _roll(self, d: date, step: int) -> date:
        start = d
        for _ in range(_MAX_ROLL_DAYS + 1):
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise ScheduleError(f"calendar {self.name}: no business day within {_MAX_ROLL_DAYS} days of {start}")

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED:
            return d
        if bdc is BusinessDayConvention.FOLLOWING:
            return self._roll(d, 1)
        if bdc is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        forward = self._roll(d, 1)
        if forward.month != d.month:
            return self._roll(d, -1)
        return forward

    def advance_business_days(self, d: date, n: int) -> date:
        """Move n business days (negative n moves backwards); d itself need not be a business day."""
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        while remaining:
            d += timedelta(days=step)
            if self.is_business_day(d):
                remaining -= 1
        return d


_MAX_ROLL_DAYS = 31


@lru_cache(maxsize=4096)
def _year_holidays(cal: Calendar, year: int) -> frozenset[date]:
    """All holidays falling in `year`, including observances shifted across a year end."""
    found: set[date] = set(cal.holidays)
    for y in (year - 1, year, year + 1):
        for rule in cal.rules:
            found.update(_rule_dates(rule, y))
    return frozenset(d for d in found if d.year == year)


_FRI, _MON, _THU = 4, 0, 3

TARGET = Calendar(
    "TARGET",
    rules=(
        FixedDate(1, 1, from_year=1999),
        EasterOffset(-2, from_year=2000),
        EasterOffset(1, from_year=2000),
        FixedDate(5, 1, from_year=2000),
        FixedDate(12, 25, from_year=1999),
        FixedDate(12, 26, from_year=2000),
        FixedDate(12, 31, from_year=1998, to_year=1999),
        FixedDate(12, 31, from_year=2001, to_year=2001),
    ),
)

# Federal Reserve / Treasury settlement schedule.  New Year's Day moves only from Sunday
# (a Saturday 1 January is not observed on 31 December).
US_GOVT = Calendar(
    "US_GOVT",
    # One-off closures: national days of mourning (Reagan 2004, Bush 2018) and Hurricane Sandy.
    holidays=frozenset({date(2004, 6, 11), date(2012, 10, 30), date(2018, 12, 5)}),
    rules=(
        FixedDate(1, 1, Observance.SUNDAY_TO_MONDAY),
        NthWeekday(1, _MON, 3, from_year=1983),
        NthWeekday(2, _MON, 3),
        EasterOffset(-2, open_if_day_at_most=7),
        NthWeekday(5, _MON, -1),
        FixedDate(6, 19, Observance.NEAREST_WEEKDAY, from_year=2022),
        FixedDate(7, 4, Observance.NEAREST_WEEKDAY),
        NthWeekday(9, _MON, 1),
        NthWeekday(10, _MON, 2),
        # Saturday Veterans Day is not observed on Friday (Federal Reserve rule).
        FixedDate(11, 11, Observance.SUNDAY_TO_MONDAY),
        NthWeekday(11, _THU, 4),
        FixedDate(12, 25, Observance.NEAREST_WEEKDAY),
    ),
)

_REGISTRY: dict[str, Calendar] = {
    "NONE": Calendar("NONE", weekend=frozenset()),
    "WEEKEND": Calendar("WEEKEND"),
    # Illustrative fixed-date holidays only (Republic Day, Independence Day, Gandhi Jayanti,
    # Christmas); kept so v1 sample data stays valid.
    "IN_SAMPLE": Calendar(
        "IN_SAMPLE",
        rules=(
            FixedDate(1, 26),
            FixedDate(8, 15),
            FixedDate(10, 2),
            FixedDate(12, 25),
        ),
    ),
    "TARGET": TARGET,
    "US_GOVT": US_GOVT,
}


def load_calendar_file(path: str | None = None, *, resource: str | None = None) -> Calendar:
    """Load a data calendar from JSON {name, coverage, holidays[], source}."""
    if resource is not None:
        text = resources.files("bondpricer.conventions").joinpath("data", resource).read_text()
    elif path is not None:
        with open(path) as fh:
            text = fh.read()
    else:
        raise ValueError("give a path or a packaged resource name")
    raw = json.loads(text)
    lo, hi = raw["coverage"]
    holidays = frozenset(date.fromisoformat(s) for s in raw["holidays"])
    outside = [d for d in holidays if not lo <= d.year <= hi]
    if outside:
        raise ScheduleError(f"{raw['name']}: holidays outside declared coverage: {sorted(outside)[:3]}")
    return Calendar(raw["name"], holidays=holidays, coverage=(lo, hi))


def register_calendar(cal: Calendar) -> None:
    _REGISTRY[cal.name] = cal


def get_calendar(name: str) -> Calendar:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ScheduleError(f"unknown calendar '{name}'; known: {sorted(_REGISTRY)}") from None


register_calendar(load_calendar_file(resource="in_nse_settlement_2025.json"))
