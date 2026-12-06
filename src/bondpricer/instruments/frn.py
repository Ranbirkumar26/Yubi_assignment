"""Floating-rate note term sheet.

Coupon for a period = clamp(index + spread, floor, cap), index fixed in advance at
`fixing_lag_days` business days before the period start.  Dates (the period grid, stubs, payment
adjustment) come from the same schedule builder as fixed bonds, via `schedule_sheet`, which gives
the note a zero fixed rate: only dates matter there, coupon amounts are projected at pricing time.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import Field, model_validator

from bondpricer.conventions.calendars import BusinessDayConvention
from bondpricer.conventions.daycount import DayCount
from bondpricer.instruments.fixed import CouponStep, TermSheet, _Frozen


class FrnTermSheet(_Frozen):
    instrument_type: Literal["FRN"] = "FRN"
    bond_id: str = Field(min_length=1)
    issue_date: date
    maturity_date: date
    spread: float = Field(default=0.0, ge=-0.05, le=0.5, allow_inf_nan=False)  # decimal, over the index
    frequency: int = 4
    day_count: DayCount = DayCount.ACT_360
    index_day_count: DayCount = DayCount.ACT_360
    bdc: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: str = "WEEKEND"
    eom: bool = True
    cap: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)  # on the total coupon rate
    floor: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    fixing_lag_days: int = Field(default=0, ge=0, le=10)  # business days before period start

    @model_validator(mode="after")
    def _check(self) -> FrnTermSheet:
        if DayCount.ACT_ACT_ICMA in (self.index_day_count,):
            raise ValueError("index_day_count cannot be ACT/ACT ICMA (it needs a coupon grid)")
        if self.cap is not None and self.floor is not None and self.floor > self.cap:
            raise ValueError("floor must not exceed cap")
        return self

    def schedule_sheet(self) -> TermSheet:
        return TermSheet(
            bond_id=self.bond_id,
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            coupons=(CouponStep(from_date=self.issue_date, rate=0.0),),
            frequency=self.frequency,
            day_count=self.day_count,
            bdc=self.bdc,
            calendar=self.calendar,
            eom=self.eom,
        )
