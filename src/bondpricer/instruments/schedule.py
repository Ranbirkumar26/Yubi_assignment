"""Coupon schedule construction.

Dates are generated *backwards from maturity* on the regular grid
g_k = maturity - k * (12/freq) months (each g_k computed from maturity, never
iteratively, so month-end clamping cannot drift).  The first period is a short
or long stub when issue does not fall on the grid.  The unadjusted grid drives
accrual and ACT/ACT ICMA; business-day adjustment affects payment dates only,
which is the market convention for fixed-rate bonds.
"""

from __future__ import annotations

import calendar as _cal
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from bondpricer.conventions.calendars import get_calendar
from bondpricer.conventions.daycount import DayCount, is_last_day_of_month, year_fraction
from bondpricer.errors import ScheduleError
from bondpricer.instruments.fixed import StubType, TermSheet


def add_months(d: date, months: int, *, eom: bool = False) -> date:
    total = d.year * 12 + (d.month - 1) + months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    last = _cal.monthrange(year, month)[1]
    if eom and is_last_day_of_month(d):
        return date(year, month, last)
    return date(year, month, min(d.day, last))


@dataclass(frozen=True)
class Period:
    start: date  # unadjusted accrual start
    end: date  # unadjusted accrual end
    pay: date  # business-day adjusted payment date
    rate: float
    outstanding: float  # fraction of original face at period start
    amort: float  # fraction of original face repaid at period end (maturity: the remainder)


@dataclass(frozen=True)
class Schedule:
    bond_id: str
    periods: tuple[Period, ...]
    grid: tuple[date, ...]  # sorted regular coupon dates covering [issue, maturity]
    period_fractions: tuple[float, ...]  # day-count fraction of each full period (settlement independent)
    day_count: DayCount
    frequency: int
    maturity: date

    def fraction(self, d1: date, d2: date) -> float:
        """Day-count fraction between two dates inside the schedule's span."""
        return year_fraction(
            self.day_count, d1, d2, maturity=self.maturity, grid=self.grid, freq=self.frequency
        )


def _rate_at(ts: TermSheet, d: date) -> float:
    rate = ts.coupons[0].rate
    for step in ts.coupons:
        if step.from_date <= d:
            rate = step.rate
        else:
            break
    return rate


@lru_cache(maxsize=65536)
def build_schedule(ts: TermSheet) -> Schedule:
    step = 12 // ts.frequency
    k = 0
    grid_desc = [ts.maturity_date]
    while grid_desc[-1] > ts.issue_date:
        k += 1
        grid_desc.append(add_months(ts.maturity_date, -k * step, eom=ts.eom))
    grid = tuple(reversed(grid_desc))  # grid[0] <= issue_date

    # Regular boundaries strictly after issue; issue itself opens the first period.
    boundaries = [g for g in grid if g > ts.issue_date]
    if ts.first_stub is StubType.LONG and grid[0] != ts.issue_date and len(boundaries) >= 2:
        boundaries = boundaries[1:]
    starts = [ts.issue_date] + boundaries[:-1]
    ends = boundaries

    cal = get_calendar(ts.calendar)
    amort_by_date = {a.date: a.fraction for a in ts.amortization}
    end_set = set(ends[:-1])
    for label, dates in (
        ("amortization", amort_by_date),
        ("call", {c.date: 0 for c in ts.calls}),
        ("put", {c.date: 0 for c in ts.puts}),
    ):
        bad = [d for d in dates if d not in end_set]
        if bad:
            raise ScheduleError(f"{ts.bond_id}: {label} date(s) {bad} are not coupon period ends")

    if ts.ex_coupon_days:
        for s, e in zip(starts, ends, strict=True):
            ex = cal.advance_business_days(cal.adjust(e, ts.bdc), -ts.ex_coupon_days)
            if ex <= s:
                raise ScheduleError(f"{ts.bond_id}: ex-coupon date {ex} falls on or before period start {s}")
    periods: list[Period] = []
    outstanding = 1.0
    for s, e in zip(starts, ends, strict=True):
        amort = outstanding if e == ts.maturity_date else amort_by_date.get(e, 0.0)
        periods.append(
            Period(
                start=s,
                end=e,
                pay=cal.adjust(e, ts.bdc),
                rate=_rate_at(ts, s),
                outstanding=outstanding,
                amort=amort,
            )
        )
        outstanding -= amort
    sched = Schedule(
        bond_id=ts.bond_id,
        periods=tuple(periods),
        grid=grid,
        period_fractions=(),
        day_count=ts.day_count,
        frequency=ts.frequency,
        maturity=ts.maturity_date,
    )
    # Coupon amounts do not depend on settlement, so compute them once per schedule.
    fractions = tuple(sched.fraction(p.start, p.end) for p in periods)
    return Schedule(
        sched.bond_id, sched.periods, sched.grid, fractions, sched.day_count, sched.frequency, sched.maturity
    )
