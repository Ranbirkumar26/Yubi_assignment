"""Business-day calendars and date rolling.

Fixed-date holidays are rule based (month, day) so the calendar is valid for
any year without shipping a year table; ad-hoc dated holidays can be added for
movable feasts.  Rolling is bounded so a degenerate calendar (every day a
holiday) fails loudly instead of looping forever.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum

from bondpricer.errors import ScheduleError


class BusinessDayConvention(StrEnum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


_MAX_ROLL_DAYS = 31


@dataclass(frozen=True)
class Calendar:
    name: str
    weekend: frozenset[int] = frozenset({5, 6})  # Monday=0
    fixed_holidays: frozenset[tuple[int, int]] = frozenset()
    holidays: frozenset[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        if d.weekday() in self.weekend:
            return False
        if (d.month, d.day) in self.fixed_holidays:
            return False
        return d not in self.holidays

    def _roll(self, d: date, step: int) -> date:
        for _ in range(_MAX_ROLL_DAYS + 1):
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise ScheduleError(f"calendar {self.name}: no business day within {_MAX_ROLL_DAYS} days of {d}")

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


_REGISTRY: dict[str, Calendar] = {
    "NONE": Calendar("NONE", weekend=frozenset()),
    "WEEKEND": Calendar("WEEKEND"),
    # Illustrative fixed-date holidays only (Republic Day, Independence Day,
    # Gandhi Jayanti, Christmas); movable holidays are not modelled.
    "IN_SAMPLE": Calendar("IN_SAMPLE", fixed_holidays=frozenset({(1, 26), (8, 15), (10, 2), (12, 25)})),
}


def register_calendar(cal: Calendar) -> None:
    _REGISTRY[cal.name] = cal


def get_calendar(name: str) -> Calendar:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ScheduleError(f"unknown calendar '{name}'; known: {sorted(_REGISTRY)}") from None
