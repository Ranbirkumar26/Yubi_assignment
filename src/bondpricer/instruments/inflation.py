"""Inflation-linked (TIPS style) bond term sheet.

The coupon rate is real and applies to inflation-adjusted principal.  `base_cpi` is the reference
CPI on the dated date; when omitted it is read from the CPI history, which is what makes a bond
auditable against the published index ratio.  Only the real-yield quote convention is built in:
price = real clean price x index ratio.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import Field

from bondpricer.conventions.calendars import BusinessDayConvention
from bondpricer.conventions.daycount import DayCount
from bondpricer.instruments.fixed import CouponStep, StubCompounding, TermSheet, _Frozen


class IlbTermSheet(_Frozen):
    instrument_type: Literal["ILB"] = "ILB"
    bond_id: str = Field(min_length=1)
    issue_date: date  # dated date: interest accrues and the base CPI is struck from here
    maturity_date: date
    real_coupon: float = Field(ge=0.0, le=0.5, allow_inf_nan=False)
    frequency: int = 2
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    bdc: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: str = "US_GOVT"
    eom: bool = True
    base_cpi: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    deflation_floor: bool = True  # principal at maturity is at least par
    stub_compounding: StubCompounding = StubCompounding.SIMPLE

    def real_sheet(self) -> TermSheet:
        """The bond as a plain fixed bond in real terms (the quote convention's cash flows)."""
        return TermSheet(
            bond_id=self.bond_id,
            issue_date=self.issue_date,
            maturity_date=self.maturity_date,
            coupons=(CouponStep(from_date=self.issue_date, rate=self.real_coupon),),
            frequency=self.frequency,
            day_count=self.day_count,
            bdc=self.bdc,
            calendar=self.calendar,
            eom=self.eom,
            stub_compounding=self.stub_compounding,
        )
