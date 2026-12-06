"""Floating-rate note valuation.

Two views, because they answer different questions:
* `value_frn`: curve valuation.  Coupons are projected from a projection curve (simple forward
  over the accrual period, in the index day count), optionality is priced with Bachelier on that
  forward, and everything is discounted on a discount curve.  Single-curve use gives the
  textbook invariant: zero spread, on a reset date, price par.
* `flat_index_margin`: the US Treasury discount-margin convention.  Index held flat at its
  current fixing, so the note is a fixed-coupon bond at (index + spread) and the margin is the
  yield spread over the index.  This is what auction results publish.

Coupon ownership and the schedule come from the shared schedule builder.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np

from bondpricer.conventions.calendars import get_calendar
from bondpricer.conventions.daycount import year_fraction
from bondpricer.errors import ConvergenceError, MarketDataError, PricingError
from bondpricer.instruments.fixed import CouponStep, StubCompounding
from bondpricer.instruments.frn import FrnTermSheet
from bondpricer.instruments.schedule import build_schedule
from bondpricer.market.curve import DiscountCurve
from bondpricer.pricing import bachelier
from bondpricer.types import FloatArray


@dataclass(frozen=True)
class FrnValuation:
    dirty: float
    clean: float
    accrued: float
    pay_dates: tuple[date, ...]
    cash: FloatArray  # expected cash flow per 100 face at each payment date
    coupon_rates: FloatArray  # expected annual coupon rate of each live period
    projected: tuple[bool, ...]  # False where the fixing is already known


def _clamp(rate: float, cap: float | None, floor: float | None) -> float:
    if cap is not None:
        rate = min(rate, cap)
    if floor is not None:
        rate = max(rate, floor)
    return rate


def value_frn(
    ts: FrnTermSheet,
    settlement: date,
    discount: DiscountCurve,
    projection: DiscountCurve | None = None,
    fixings: Mapping[date, float] | None = None,
    normal_vol: float = 0.0,
    margin: float = 0.0,
) -> FrnValuation:
    """`margin` is added to every projected index rate (used by the required-margin solver)."""
    proj = projection or discount
    fixings = fixings or {}
    if normal_vol < 0.0:
        raise PricingError("normal_vol must be non-negative")
    sched = build_schedule(ts.schedule_sheet())
    live = [i for i, p in enumerate(sched.periods) if p.end > settlement]
    if not live:
        raise PricingError(f"{ts.bond_id}: settlement {settlement} is on or after maturity")
    if settlement < sched.periods[0].start:
        raise PricingError(f"{ts.bond_id}: settlement {settlement} precedes issue {ts.issue_date}")
    cal = get_calendar(ts.calendar)

    pays: list[date] = []
    cash: list[float] = []
    rates: list[float] = []
    projected: list[bool] = []
    for i in live:
        p = sched.periods[i]
        fix_date = cal.advance_business_days(p.start, -ts.fixing_lag_days) if ts.fixing_lag_days else p.start
        t_fix = proj.year_fraction(fix_date)
        # A fixing dated today may not be published yet: use it if supplied, else project it
        # (with zero optionality time).  A fixing in the past must be supplied.
        if fix_date in fixings and t_fix <= 0.0:
            rate = _clamp(fixings[fix_date] + ts.spread, ts.cap, ts.floor)
            projected.append(False)
        elif t_fix < 0.0:
            raise MarketDataError(f"{ts.bond_id}: no index fixing for {fix_date}")
        else:
            tau_idx = year_fraction(ts.index_day_count, p.start, p.end)
            df_s = proj.df(np.asarray([proj.year_fraction(p.start)]))[0]
            df_e = proj.df(np.asarray([proj.year_fraction(p.end)]))[0]
            fwd = float((df_s / df_e - 1.0) / tau_idx) + margin
            std = normal_vol * np.sqrt(max(t_fix, 0.0))
            rate = fwd + ts.spread
            if ts.cap is not None:
                rate -= bachelier.call(fwd, ts.cap - ts.spread, std)
            if ts.floor is not None:
                rate += bachelier.put(fwd, ts.floor - ts.spread, std)
            projected.append(True)
        rates.append(rate)
        amount = rate * 100.0 * sched.period_fractions[i]
        if i == len(sched.periods) - 1:
            amount += 100.0
        cash.append(amount)
        pays.append(p.pay)

    t_pay = np.asarray([discount.year_fraction(d) for d in pays])
    df_set = discount.df(np.asarray([discount.year_fraction(settlement)]))[0]
    cash_arr = np.asarray(cash)
    dirty = float(np.sum(cash_arr * discount.df(t_pay) / df_set))
    start = sched.periods[live[0]].start
    accrued = rates[0] * 100.0 * sched.fraction(start, settlement)
    return FrnValuation(
        dirty, dirty - accrued, accrued, tuple(pays), cash_arr, np.asarray(rates), tuple(projected)
    )


def required_margin(
    ts: FrnTermSheet,
    settlement: date,
    clean_price: float,
    discount: DiscountCurve,
    projection: DiscountCurve | None = None,
    fixings: Mapping[date, float] | None = None,
    normal_vol: float = 0.0,
) -> float:
    """Extra margin over the projected index that reprices the note.  Monotone, so bisection."""

    def gap(m: float) -> float:
        v = value_frn(ts, settlement, discount, projection, fixings, normal_vol, margin=m)
        return v.clean - clean_price

    lo, hi = -0.25, 0.75
    g_lo, g_hi = gap(lo), gap(hi)
    if g_lo * g_hi > 0:
        raise ConvergenceError(f"{ts.bond_id}: price {clean_price} outside the attainable range")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        g_mid = gap(mid)
        if g_mid * g_lo > 0:
            lo, g_lo = mid, g_mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)


def flat_index_margin(ts: FrnTermSheet, settlement: date, clean_price: float, index_rate: float) -> float:
    """Treasury-style discount margin: yield of the flat-index fixed bond minus the index rate."""
    from bondpricer.engine import Request, price_book  # local import: engine imports the pricing layer

    sheet = ts.schedule_sheet().model_copy(
        update={
            "coupons": (CouponStep(from_date=ts.issue_date, rate=index_rate + ts.spread),),
            "stub_compounding": StubCompounding.SIMPLE,
        }
    )
    res = price_book({ts.bond_id: sheet}, [Request(ts.bond_id, settlement, clean_price=clean_price)])[0]
    if res.error:
        raise ConvergenceError(res.error)
    return res.ytm - index_rate
