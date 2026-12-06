"""Day-count fractions.

Design notes:
* Everything is computed from calendar dates with integer arithmetic until the
  final division, so results are bit-reproducible across platforms.
* ACT/ACT ICMA is not a pure function of two dates: it needs the regular
  coupon grid (the notional periods).  It is therefore computed by overlap with
  that grid, which also yields the correct quasi-period treatment of short and
  long stubs and of accrued interest at an arbitrary settlement date.
* 30E/360 ISDA needs the maturity date (February end-of-month exception).
"""

from __future__ import annotations

import calendar as _cal
from bisect import bisect_right
from collections.abc import Sequence
from datetime import date
from enum import StrEnum

from bondpricer.errors import PricingError


class DayCount(StrEnum):
    ACT_360 = "ACT_360"
    ACT_365F = "ACT_365F"
    ACT_ACT_ISDA = "ACT_ACT_ISDA"
    ACT_ACT_ICMA = "ACT_ACT_ICMA"
    THIRTY_360_US = "THIRTY_360_US"
    THIRTY_E_360 = "THIRTY_E_360"
    THIRTY_E_360_ISDA = "THIRTY_E_360_ISDA"


def is_last_day_of_month(d: date) -> bool:
    return d.day == _cal.monthrange(d.year, d.month)[1]


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and is_last_day_of_month(d)


def _days_in_year(year: int) -> int:
    return 366 if _cal.isleap(year) else 365


def _days360(y1: int, m1: int, d1: int, y2: int, m2: int, d2: int) -> int:
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def thirty_360_us(d1: date, d2: date) -> float:
    """NASD / US 30/360 including the February end-of-month rules, applied in
    the order the convention specifies (order matters for Feb 28/29 -> 31)."""
    a, b = d1.day, d2.day
    if _is_last_day_of_feb(d1) and _is_last_day_of_feb(d2):
        b = 30
    if _is_last_day_of_feb(d1):
        a = 30
    if b == 31 and a >= 30:
        b = 30
    if a == 31:
        a = 30
    return _days360(d1.year, d1.month, a, d2.year, d2.month, b) / 360.0


def thirty_e_360(d1: date, d2: date) -> float:
    a, b = min(d1.day, 30), min(d2.day, 30)
    return _days360(d1.year, d1.month, a, d2.year, d2.month, b) / 360.0


def thirty_e_360_isda(d1: date, d2: date, maturity: date | None) -> float:
    a = 30 if is_last_day_of_month(d1) else d1.day
    # The Feb exception only applies when d2 is the final maturity date.
    is_final_feb = maturity is not None and d2 == maturity and d2.month == 2
    b = 30 if (is_last_day_of_month(d2) and not is_final_feb) else d2.day
    return _days360(d1.year, d1.month, a, d2.year, d2.month, b) / 360.0


def act_act_isda(d1: date, d2: date) -> float:
    if d1.year == d2.year:
        return (d2 - d1).days / _days_in_year(d1.year)
    head = (date(d1.year + 1, 1, 1) - d1).days / _days_in_year(d1.year)
    tail = (d2 - date(d2.year, 1, 1)).days / _days_in_year(d2.year)
    return head + (d2.year - d1.year - 1) + tail


def act_act_icma(d1: date, d2: date, grid: Sequence[date], freq: int) -> float:
    """Fraction of year = sum over regular periods of (overlap days / period
    days) / freq.  `grid` must be the sorted regular coupon dates and must
    bracket [d1, d2]."""
    if d2 < d1:
        raise PricingError(f"day count end {d2} precedes start {d1}")
    if d1 == d2:
        return 0.0
    if grid[0] > d1 or grid[-1] < d2:
        raise PricingError("ICMA grid does not cover the requested interval")
    total = 0.0
    # Only periods overlapping [d1, d2] matter; bisect keeps this O(log n + k), not O(grid).
    i = max(bisect_right(grid, d1) - 1, 0)
    while i + 1 < len(grid) and grid[i] < d2:
        lo, hi = grid[i], grid[i + 1]
        a = d1 if d1 > lo else lo
        b = d2 if d2 < hi else hi
        if b > a:
            total += (b - a).days / (hi - lo).days
        i += 1
    return total / freq


def year_fraction(
    conv: DayCount,
    d1: date,
    d2: date,
    *,
    maturity: date | None = None,
    grid: Sequence[date] | None = None,
    freq: int | None = None,
) -> float:
    if d2 < d1:
        raise PricingError(f"day count end {d2} precedes start {d1}")
    if conv is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if conv is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if conv is DayCount.ACT_ACT_ISDA:
        return act_act_isda(d1, d2)
    if conv is DayCount.ACT_ACT_ICMA:
        if grid is None or freq is None:
            raise PricingError("ACT/ACT ICMA requires the coupon grid and frequency")
        return act_act_icma(d1, d2, grid, freq)
    if conv is DayCount.THIRTY_360_US:
        return thirty_360_us(d1, d2)
    if conv is DayCount.THIRTY_E_360:
        return thirty_e_360(d1, d2)
    if conv is DayCount.THIRTY_E_360_ISDA:
        return thirty_e_360_isda(d1, d2, maturity)
    raise PricingError(f"unsupported day count {conv}")
