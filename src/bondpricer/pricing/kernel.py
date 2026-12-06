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
* StubCompounding.SIMPLE (US Treasury, 31 CFR 356 App. B) discounts the fractional first
  period with simple interest: P_dirty = [sum_j CF_j / (1 + y/f)^j] / (1 + w*y/f).  Verified
  against TreasuryDirect auction prices to 6 decimals; it differs from the compound form
  only inside a coupon period (w strictly between 0 and 1).
* Prices are quoted per 100 of the face outstanding at settlement.
* Ex-coupon (ex_coupon_days > 0): from the ex date the live coupon is excluded, accrued turns negative.
* The kernel accumulates column by column in a fixed left-to-right order.  Padding
  columns hold exactly 0.0, and x + 0.0 == x, so a bond's price is bitwise
  independent of the batch width and composition.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from functools import cached_property, lru_cache

import numpy as np
from numpy.typing import NDArray

from bondpricer.conventions.calendars import get_calendar
from bondpricer.errors import PricingError
from bondpricer.instruments.fixed import StubCompounding, TermSheet
from bondpricer.instruments.schedule import Schedule, build_schedule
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
    # Fractional first period w for SIMPLE stub compounding (expo then holds whole periods j);
    # 0.0 selects plain compounding where expo already includes w.
    simple_w: float = 0.0


@dataclass(frozen=True)
class CashPlan:
    """Settlement-independent cash-flow arrays of a term sheet, built once and sliced per request.

    Everything that depends on the settlement date (first live period, stub exponent, accrued,
    ex-coupon) is cheap scalar work on top of these arrays; building them per request was the
    dominant Python cost of the batch engine.
    """

    ends: tuple[date, ...]
    pay_dates: tuple[date, ...]
    coupon: FloatArray  # per period, per 100 of original face
    base_cash: FloatArray  # coupon + scheduled amortisation at par
    maturity_cash: FloatArray  # base_cash with the final principal at the redemption price
    outstanding: FloatArray  # fraction of original face at period start
    call_final: dict[int, tuple[date, float]]  # period index -> (call date, final-period cash at call)


@lru_cache(maxsize=65536)
def cash_plan(ts: TermSheet) -> CashPlan:
    sched = build_schedule(ts)
    periods = sched.periods
    coupon = np.asarray(
        [p.rate * p.outstanding * 100.0 * f for p, f in zip(periods, sched.period_fractions, strict=True)]
    )
    amort_par = np.asarray([p.amort * 100.0 for p in periods])
    outstanding = np.asarray([p.outstanding for p in periods])
    base_cash = coupon + amort_par
    maturity_cash = base_cash.copy()
    # At maturity the amortisation entry is the whole remainder, redeemed at the redemption price.
    maturity_cash[-1] = coupon[-1] + periods[-1].amort * ts.redemption_price
    period_end_idx = {p.end: i for i, p in enumerate(periods)}
    call_final: dict[int, tuple[date, float]] = {}
    for call in ts.calls:
        idx = period_end_idx[call.date]
        p = periods[idx]
        call_final[idx] = (call.date, coupon[idx] + p.amort * 100.0 + (p.outstanding - p.amort) * call.price)
    return CashPlan(
        tuple(p.end for p in periods),
        tuple(p.pay for p in periods),
        coupon,
        base_cash,
        maturity_cash,
        outstanding,
        call_final,
    )


def build_scenarios(
    ts: TermSheet, sched: Schedule, settlement: date, plan: CashPlan | None = None
) -> list[Scenario]:
    """Redemption scenarios at `settlement`.  Batch callers pass a prebuilt `plan` so the term
    sheet is hashed once per distinct bond instead of once per request."""
    if settlement < ts.issue_date:
        raise PricingError(f"{ts.bond_id}: settlement {settlement} precedes issue {ts.issue_date}")
    plan = plan or cash_plan(ts)
    first = bisect_right(plan.ends, settlement)  # first period whose end is after settlement
    if first == len(plan.ends):
        raise PricingError(f"{sched.bond_id}: settlement {settlement} is on or after maturity")
    live = sched.periods[first]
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

    simple = ts.stub_compounding is StubCompounding.SIMPLE
    simple_w = w if simple else 0.0
    offset = 0.0 if simple else w

    def scenario(label: str, last: int, cash: FloatArray) -> Scenario:
        cash = cash / rebase
        if ex_coupon:
            cash[0] -= plan.coupon[first] / rebase
        expo = np.arange(last - first + 1, dtype=np.float64) + offset
        return Scenario(label, f, expo, cash, plan.pay_dates[first : last + 1], accrued, simple_w)

    last_idx = len(plan.ends) - 1
    scenarios = [scenario("MATURITY", last_idx, plan.maturity_cash[first:])]
    for idx, (call_date, final_cash) in plan.call_final.items():
        if call_date <= settlement or idx < first:
            continue
        cash = plan.base_cash[first : idx + 1].copy()
        cash[-1] = final_cash
        scenarios.append(scenario(f"CALL@{call_date.isoformat()}", idx, cash))
    return scenarios


@dataclass(frozen=True)
class Kernel:
    dirty: FloatArray
    d1: FloatArray  # dP/dy
    d2: FloatArray  # d2P/dy2
    mac_num: FloatArray  # sum(pv * exponent)


@dataclass(frozen=True)
class Rows:
    """Padded scenario matrices, one row per scenario, plus true row lengths for the CSR view."""

    expo: FloatArray
    cash: FloatArray
    freq: FloatArray
    simple_w: FloatArray
    lengths: NDArray[np.int64]

    @cached_property
    def csr(self) -> tuple[FloatArray, FloatArray, NDArray[np.int64]]:
        """Flat (expo, cash) with per-row offsets: no padding, for the compiled backend."""
        m = self.cash.shape[1]
        mask = np.arange(m)[None, :] < self.lengths[:, None]
        offsets = np.concatenate([[0], np.cumsum(self.lengths)]).astype(np.int64)
        return np.ascontiguousarray(self.expo[mask]), np.ascontiguousarray(self.cash[mask]), offsets


def evaluate(y: FloatArray, rows: Rows) -> Kernel:
    """Dirty price and analytic derivatives for rows of padded (n, m) matrices.

    With g = 1 + w*y/f (w = 0 for compounding rows, so g == 1 exactly and the formulas
    collapse to the plain compound case bit for bit): P = D / g, where D is the compound sum.
    """
    expo, cash, freq = rows.expo, rows.cash, rows.freq
    n, m = cash.shape
    base = 1.0 + y / freq
    with np.errstate(all="ignore"):
        lb = np.log(base)
        d = np.zeros(n)
        s1 = np.zeros(n)
        s2 = np.zeros(n)
        for j in range(m):
            e = expo[:, j]
            pv = cash[:, j] * np.exp(-e * lb)
            d += pv
            s1 += pv * e
            s2 += pv * (e * (e + 1.0))
        d1 = -s1 / (freq * base)
        d2 = s2 / (freq * freq * base * base)
        g = 1.0 + rows.simple_w * y / freq
        gp = rows.simple_w / freq
        p = d / g
        dp = d1 / g - d * gp / (g * g)
        ddp = d2 / g - 2.0 * d1 * gp / (g * g) + 2.0 * d * gp * gp / (g * g * g)
        mac_num = -dp * freq * base
    return Kernel(p, dp, ddp, mac_num)


def pad_rows(scenarios: list[Scenario]) -> Rows:
    m = max(len(s.cash) for s in scenarios)
    n = len(scenarios)
    expo = np.zeros((n, m))
    cash = np.zeros((n, m))
    freq = np.empty(n)
    simple_w = np.empty(n)
    for i, s in enumerate(scenarios):
        k = len(s.cash)
        expo[i, :k] = s.expo
        cash[i, :k] = s.cash
        freq[i] = s.freq
        simple_w[i] = s.simple_w
    lengths = np.asarray([len(s.cash) for s in scenarios], dtype=np.int64)
    return Rows(expo, cash, freq, simple_w, lengths)
