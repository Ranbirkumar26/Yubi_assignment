"""FRN parity with QuantLib: projected coupons, spread, and Bachelier-priced caps/floors.

Setup mirrors the conventions here: weekend-only calendar, unadjusted dates, index fixed on the
period start with no lag, ACT/360 accrual and index fraction, one flat continuously compounded
curve for projection and discounting, normal optionlet vol.

The maturity is chosen so every quarterly date (2024-2027, the 15th) is a weekday.  QuantLib moves
an index value date that lands on a weekend to the next business day before projecting, so a
weekend-dated period is projected over slightly different dates (about 4e-5 of price here); this
engine projects over the unadjusted accrual dates.  That is a convention choice, not an error.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest
import QuantLib as ql

from bondpricer.instruments.frn import FrnTermSheet
from bondpricer.market.curve import Curve
from bondpricer.pricing.frn import value_frn

TODAY = date(2024, 1, 15)


def _q(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _ql_frn(
    ts: FrnTermSheet, rate: float, vol: float
) -> tuple[ql.FloatingRateBond, ql.YieldTermStructureHandle]:
    ql.Settings.instance().evaluationDate = _q(TODAY)
    curve = ql.YieldTermStructureHandle(ql.FlatForward(_q(TODAY), rate, ql.Actual365Fixed(), ql.Continuous))
    cal = ql.WeekendsOnly()
    index = ql.IborIndex(
        "IDX", ql.Period(3, ql.Months), 0, ql.USDCurrency(), cal, ql.Unadjusted, False, ql.Actual360(), curve
    )
    sched = ql.Schedule(
        _q(ts.issue_date), _q(ts.maturity_date), ql.Period(ql.Quarterly), cal,
        ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, False,
    )  # fmt: skip
    caps = [ts.cap] if ts.cap is not None else []
    floors = [ts.floor] if ts.floor is not None else []
    bond = ql.FloatingRateBond(
        0,
        100.0,
        sched,
        index,
        ql.Actual360(),
        ql.Unadjusted,
        0,
        [1.0],
        [ts.spread],
        caps,
        floors,
        False,
        100.0,
    )
    vol_h = ql.OptionletVolatilityStructureHandle(
        ql.ConstantOptionletVolatility(0, cal, ql.Unadjusted, vol, ql.Actual365Fixed(), ql.Normal)
    )
    ql.setCouponPricer(bond.cashflows(), ql.BlackIborCouponPricer(vol_h))
    bond.setPricingEngine(ql.DiscountingBondEngine(curve))
    return bond, curve


def _ours(ts: FrnTermSheet, rate: float, vol: float) -> float:
    t = np.array([0.0, 1.0, 12.0])
    return value_frn(ts, TODAY, Curve(TODAY, t, -rate * t), normal_vol=vol).clean


def frn(**kw) -> FrnTermSheet:
    base = dict(
        bond_id="F", issue_date=TODAY, maturity_date=date(2027, 1, 15), frequency=4,
        bdc="UNADJUSTED", calendar="WEEKEND", eom=False,
    )  # fmt: skip
    base.update(kw)
    return FrnTermSheet(**base)


@pytest.mark.parametrize("spread", [0.0, 0.0075, -0.002])
@pytest.mark.parametrize("rate", [0.01, 0.04])
def test_plain_frn_matches(spread: float, rate: float) -> None:
    ts = frn(spread=spread)
    bond, _ = _ql_frn(ts, rate, 0.01)
    assert _ours(ts, rate, 0.01) == pytest.approx(bond.cleanPrice(), abs=1e-7)


@pytest.mark.parametrize("vol", [0.002, 0.008, 0.02])
@pytest.mark.parametrize(("cap", "floor"), [(0.045, None), (None, 0.035), (0.05, 0.03)])
def test_capped_floored_frn_matches_under_normal_vol(
    vol: float, cap: float | None, floor: float | None
) -> None:
    ts = frn(spread=0.002, cap=cap, floor=floor)
    bond, _ = _ql_frn(ts, 0.04, vol)
    assert _ours(ts, 0.04, vol) == pytest.approx(bond.cleanPrice(), abs=1e-6)
