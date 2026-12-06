"""Strictly validated term sheets.

Everything a pricing run depends on is in this frozen (hashable) model, so it
doubles as the cache key for schedule construction.  Validation is deliberately
hostile: NaN/inf, unsorted or duplicated steps, over-amortisation and unknown
frequencies are rejected here so the numeric core never sees them.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bondpricer.conventions.calendars import BusinessDayConvention
from bondpricer.conventions.daycount import DayCount

VALID_FREQUENCIES = (1, 2, 4, 12)
_MAX_TENOR_YEARS = 100


class StubType(StrEnum):
    SHORT = "SHORT"
    LONG = "LONG"


class StubCompounding(StrEnum):
    """How the fractional first period w is discounted.

    COMPOUND: (1 + y/f)^w, the street/ICMA convention.
    SIMPLE:   1 + w*y/f on the fractional piece and (1 + y/f)^j on whole periods, the
              US Treasury convention (31 CFR 356 Appendix B).  The two agree when w is 0 or 1.
    """

    COMPOUND = "COMPOUND"
    SIMPLE = "SIMPLE"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CouponStep(_Frozen):
    from_date: date
    rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)  # annual, decimal


class AmortStep(_Frozen):
    date: date
    fraction: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)  # of original face


class CallStep(_Frozen):
    date: date
    price: float = Field(gt=0.0, le=1000.0, allow_inf_nan=False)  # per 100 of outstanding


class TermSheet(_Frozen):
    instrument_type: Literal["FIXED"] = "FIXED"
    bond_id: str = Field(min_length=1)
    issue_date: date
    maturity_date: date
    coupons: tuple[CouponStep, ...] = Field(min_length=1)
    frequency: int = 2
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: str = "WEEKEND"
    eom: bool = True
    first_stub: StubType = StubType.SHORT
    amortization: tuple[AmortStep, ...] = ()
    calls: tuple[CallStep, ...] = ()
    # Holder puts (price per 100 outstanding).  Only the lattice engine values them; the yield
    # engine ignores them because yield-to-put is not a worst-case measure.
    puts: tuple[CallStep, ...] = ()
    redemption_price: float = Field(default=100.0, gt=0.0, le=1000.0, allow_inf_nan=False)
    # Business days before the payment date on which the bond trades ex-coupon (0 = no ex period).
    ex_coupon_days: int = Field(default=0, ge=0, le=30)
    stub_compounding: StubCompounding = StubCompounding.COMPOUND

    @field_validator("frequency")
    @classmethod
    def _freq(cls, v: int) -> int:
        if v not in VALID_FREQUENCIES:
            raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> TermSheet:
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be after issue_date")
        if (self.maturity_date.year - self.issue_date.year) > _MAX_TENOR_YEARS:
            raise ValueError(f"tenor exceeds {_MAX_TENOR_YEARS} years")

        starts = [c.from_date for c in self.coupons]
        if starts != sorted(set(starts)):
            raise ValueError("coupon steps must have strictly increasing from_date")
        if starts[0] > self.issue_date:
            raise ValueError("first coupon step must start on or before issue_date")

        amort_dates = [a.date for a in self.amortization]
        if amort_dates != sorted(set(amort_dates)):
            raise ValueError("amortization dates must be strictly increasing and unique")
        if any(not (self.issue_date < d < self.maturity_date) for d in amort_dates):
            raise ValueError("amortization dates must fall strictly between issue and maturity")
        # Strict < 1 so a positive balance always remains for the maturity redemption.
        if sum(a.fraction for a in self.amortization) >= 1.0 - 1e-12:
            raise ValueError("amortization fractions must sum to less than 1")

        call_dates = [c.date for c in self.calls]
        if call_dates != sorted(set(call_dates)):
            raise ValueError("call dates must be strictly increasing and unique")
        if any(not (self.issue_date < d < self.maturity_date) for d in call_dates):
            raise ValueError("call dates must fall strictly between issue and maturity")
        put_dates = [c.date for c in self.puts]
        if put_dates != sorted(set(put_dates)):
            raise ValueError("put dates must be strictly increasing and unique")
        if any(not (self.issue_date < d < self.maturity_date) for d in put_dates):
            raise ValueError("put dates must fall strictly between issue and maturity")
        if set(put_dates) & set(call_dates):
            raise ValueError("a date cannot be both a call date and a put date")
        return self
