"""Inflation-linked bond valuation.

* Quote convention (what auctions publish): real yield <-> real clean price on the real cash
  flows, and invoice price = real price x index ratio at settlement.  Future inflation does not
  enter; the convention holds the settlement index ratio fixed.
* Nominal valuation: project the reference CPI with a breakeven curve, scale every real cash
  flow by the projected index ratio at its payment date, apply the deflation floor to principal,
  and discount on a nominal curve.  The floor is E[max(R_T, 1)] = R_T + put(R_T, 1) under a
  normal model for the ratio, so it carries time value when `ratio_vol` > 0 and reduces to its
  intrinsic value at zero vol.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from bondpricer.errors import ConvergenceError
from bondpricer.instruments.inflation import IlbTermSheet
from bondpricer.instruments.schedule import build_schedule
from bondpricer.market.cpi import CpiHistory
from bondpricer.market.curve import DiscountCurve
from bondpricer.pricing import bachelier
from bondpricer.pricing.kernel import build_scenarios
from bondpricer.types import FloatArray


def base_cpi_of(ts: IlbTermSheet, cpi: CpiHistory) -> float:
    return ts.base_cpi if ts.base_cpi is not None else cpi.reference_cpi(ts.issue_date)


@dataclass(frozen=True)
class IlbQuote:
    index_ratio: float
    real_yield: float
    real_clean: float
    real_accrued: float
    real_dirty: float
    nominal_clean: float  # real clean x index ratio, per 100 of original face
    nominal_accrued: float
    nominal_dirty: float  # invoice price


def quote_from_real_yield(ts: IlbTermSheet, settlement: date, real_yield: float, cpi: CpiHistory) -> IlbQuote:
    from bondpricer.engine import Request, price_book  # local import: engine sits above pricing

    res = price_book({ts.bond_id: ts.real_sheet()}, [Request(ts.bond_id, settlement, yield_=real_yield)])[0]
    if res.error:
        raise ConvergenceError(res.error)
    ratio = cpi.index_ratio(settlement, base_cpi_of(ts, cpi))
    return IlbQuote(
        ratio,
        real_yield,
        res.clean_price,
        res.accrued,
        res.dirty_price,
        res.clean_price * ratio,
        res.accrued * ratio,
        res.dirty_price * ratio,
    )


def real_yield_from_real_price(
    ts: IlbTermSheet, settlement: date, real_clean: float, cpi: CpiHistory
) -> IlbQuote:
    from bondpricer.engine import Request, price_book

    res = price_book(
        {ts.bond_id: ts.real_sheet()}, [Request(ts.bond_id, settlement, clean_price=real_clean)]
    )[0]
    if res.error:
        raise ConvergenceError(res.error)
    return quote_from_real_yield(ts, settlement, res.ytm, cpi)


@dataclass(frozen=True)
class BreakevenCurve:
    """Annually compounded zero inflation rate b(tau): linear between knots, flat outside."""

    tenors: FloatArray
    rates: FloatArray

    def ratio_growth(self, tau: float) -> float:
        b = float(np.interp(tau, self.tenors, self.rates))
        return float((1.0 + b) ** tau)


def value_ilb_nominal(
    ts: IlbTermSheet,
    settlement: date,
    discount: DiscountCurve,
    cpi: CpiHistory,
    breakeven: BreakevenCurve,
    ratio_vol: float = 0.0,
) -> float:
    """Nominal dirty price per 100 of original face, from projected index ratios."""
    sheet = ts.real_sheet()
    sc = build_scenarios(sheet, build_schedule(sheet), settlement)[0]
    ratio_set = cpi.index_ratio(settlement, base_cpi_of(ts, cpi))
    t_set = discount.year_fraction(settlement)
    df_set = discount.df(np.asarray([t_set]))[0]
    total = 0.0
    last = len(sc.cash) - 1
    for j, (pay, amount) in enumerate(zip(sc.pay_dates, sc.cash, strict=True)):
        tau = max((pay - settlement).days / 365.0, 0.0)
        ratio = ratio_set * breakeven.ratio_growth(tau)
        coupon = amount - 100.0 if j == last else amount
        flow = coupon * ratio
        if j == last:
            principal = 100.0 * ratio
            if ts.deflation_floor:
                principal += 100.0 * bachelier.put(ratio, 1.0, ratio_vol * np.sqrt(tau))
            flow += principal
        total += flow * float(discount.df(np.asarray([discount.year_fraction(pay)]))[0]) / float(df_set)
    return float(total)
