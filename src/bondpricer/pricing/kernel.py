"""Cash-flow construction and the yield-based pricing kernel.

Conventions (documented because they are what a defence will probe):
* Yield is a periodically compounded nominal annual yield at the bond's coupon
  frequency f (street / ICMA-style): P_dirty = sum_j CF_j / (1 + y/f)^(w + j)
  where w = f * accrual_fraction(settlement, next coupon) is the fractional
  first exponent (1 on a coupon date, <1 in a short stub, >1 in a long stub).
* Ownership of a coupon is decided on the *unadjusted* accrual end date; the
  business-day adjusted pay date only affects curve discounting.  A coupon
  whose accrual ends on or before settlement belongs to the seller and the
  accrued of the next period starts from zero, so no coupon is double counted.
* Prices are quoted per 100 of the face outstanding at settlement.
* Ex-coupon (ex_coupon_days > 0): from the ex date the live coupon is excluded, accrued turns negative.
* The kernel accumulates column by column in a fixed left-to-right order.  Padding
  columns hold exactly 0.0, and x + 0.0 == x, so a bond's price is bitwise
  independent of the batch width and composition.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from bondpricer.conventions.calendars import get_calendar
from bondpricer.errors import PricingError
from bondpricer.instruments.fixed import TermSheet
from bondpricer.instruments.schedule import Schedule
from bondpricer.types import FloatArray


@dataclass(frozen=True)
class Scenario:
    """One redemption scenario (to maturity or to a call date)."""

    label: str
    freq: int
    expo: FloatArray  # (m,) discount exponents in coupon periods
    cash: FloatArray  # (m,) cash flows per 100 outstanding at settlement
    pay_dates: tuple[date, ...]
    accrued: float  # per 100 outstanding at settlement


def _live_periods(sched: Schedule, settlement: date) -> int:
    for i, p in enumerate(sched.periods):
        if p.end > settlement:
            return i
    raise PricingError(f"{sched.bond_id}: settlement {settlement} is on or after maturity")


def build_scenarios(ts: TermSheet, sched: Schedule, settlement: date) -> list[Scenario]:
    if settlement < ts.issue_date:
        raise PricingError(f"{ts.bond_id}: settlement {settlement} precedes issue {ts.issue_date}")
    first = _live_periods(sched, settlement)
    periods = sched.periods
    live = periods[first]
    f = sched.frequency
    # Raw flows are per 100 of ORIGINAL face; dividing by the outstanding fraction
    # at settlement re-bases them to per 100 of face outstanding at settlement.
    rebase = live.outstanding

    w = f * sched.fraction(settlement, live.end)
    # Ex-coupon: the buyer does not receive the live coupon and accrued interest turns negative
    # (the seller owes the buyer the remaining accrual), as for UK gilts.
    ex_coupon = False
    if ts.ex_coupon_days:
        ex_date = get_calendar(ts.calendar).advance_business_days(live.pay, -ts.ex_coupon_days)
        ex_coupon = settlement >= ex_date
    if ex_coupon:
        accrued = -live.rate * 100.0 * sched.fraction(settlement, live.end)
    else:
        accrued = live.rate * 100.0 * sched.fraction(live.start, settlement)

    def flows_through(last_idx: int, final_price: float) -> tuple[list[float], list[float], list[date]]:
        cash, expo, pays = [], [], []
        for j in range(first, last_idx + 1):
            p = periods[j]
            coupon = p.rate * p.outstanding * 100.0 * sched.period_fractions[j]
            if ex_coupon and j == first:
                coupon = 0.0
            if j == last_idx:
                # Scheduled amortisation at par plus the balance left after it at the
                # final price (redemption price at maturity, call price on a call date).
                principal = p.amort * 100.0 + (p.outstanding - p.amort) * final_price
                if last_idx == len(periods) - 1:
                    principal = p.amort * final_price  # maturity: amort is the whole remainder
            else:
                principal = p.amort * 100.0
            cash.append((coupon + principal) / rebase)
            expo.append(w + (j - first))
            pays.append(p.pay)
        return expo, cash, pays

    scenarios: list[Scenario] = []
    expo, cash, pays = flows_through(len(periods) - 1, ts.redemption_price)
    scenarios.append(Scenario("MATURITY", f, np.asarray(expo), np.asarray(cash), tuple(pays), accrued))

    period_end_idx = {p.end: i for i, p in enumerate(periods)}
    for call in ts.calls:
        if call.date <= settlement:
            continue
        idx = period_end_idx[call.date]
        if idx < first:
            continue
        expo, cash, pays = flows_through(idx, call.price)
        scenarios.append(
            Scenario(
                f"CALL@{call.date.isoformat()}", f, np.asarray(expo), np.asarray(cash), tuple(pays), accrued
            )
        )
    return scenarios


@dataclass(frozen=True)
class Kernel:
    dirty: FloatArray
    d1: FloatArray  # dP/dy
    d2: FloatArray  # d2P/dy2
    mac_num: FloatArray  # sum(pv * exponent)


def evaluate(
    y: FloatArray,
    expo: FloatArray,
    cash: FloatArray,
    freq: FloatArray,
) -> Kernel:
    """Dirty price and analytic derivatives for rows of padded (n, m) matrices."""
    n, m = cash.shape
    base = 1.0 + y / freq
    with np.errstate(all="ignore"):
        lb = np.log(base)
        p = np.zeros(n)
        s1 = np.zeros(n)
        s2 = np.zeros(n)
        for j in range(m):
            e = expo[:, j]
            pv = cash[:, j] * np.exp(-e * lb)
            p += pv
            s1 += pv * e
            s2 += pv * (e * (e + 1.0))
        d1 = -s1 / (freq * base)
        d2 = s2 / (freq * freq * base * base)
    return Kernel(p, d1, d2, s1)


def pad_rows(scenarios: list[Scenario]) -> tuple[FloatArray, FloatArray, FloatArray]:
    m = max(len(s.cash) for s in scenarios)
    n = len(scenarios)
    expo = np.zeros((n, m))
    cash = np.zeros((n, m))
    freq = np.empty(n)
    for i, s in enumerate(scenarios):
        k = len(s.cash)
        expo[i, :k] = s.expo
        cash[i, :k] = s.cash
        freq[i] = s.freq
    return expo, cash, freq
