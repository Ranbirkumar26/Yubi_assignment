"""Fixed-rate bond parity with QuantLib across conventions, stubs and settlement dates.

QuantLib is a dev-only oracle.  Mapping: unadjusted accrual schedule (coupon ownership is decided
on unadjusted dates here), payment dates adjusted with the bond's calendar and convention, ICMA
bonds use ActualActual(ISMA, schedule), yields are Compounded at the coupon frequency.

QuantLib's paymentConvention is Unadjusted here on purpose: QuantLib measures yield time to the
*adjusted* payment date, whereas this engine measures yield on unadjusted accrual dates (the
street convention; adjustment only moves cash for curve discounting).  With adjusted payment
dates the two differ by a few 1e-3 in price on bonds whose coupon falls on a weekend, which is a
convention choice, not an error.  Calendar adjustment is covered by the curve-discounting parity.
Any disagreement is a bug in one side and is investigated, never absorbed into a tolerance.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

import pytest
import QuantLib as ql

from bondpricer.conventions.daycount import DayCount
from bondpricer.engine import Request, price_book
from bondpricer.instruments.fixed import CouponStep
from conftest import make_ts

FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}
CAL = {
    "WEEKEND": ql.WeekendsOnly(),
    "TARGET": ql.TARGET(),
    "US_GOVT": ql.UnitedStates(ql.UnitedStates.GovernmentBond),
}


def _q(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _qdc(dc: DayCount, sched: ql.Schedule) -> ql.DayCounter:
    return {
        DayCount.ACT_360: lambda: ql.Actual360(),
        DayCount.ACT_365F: lambda: ql.Actual365Fixed(),
        DayCount.ACT_ACT_ISDA: lambda: ql.ActualActual(ql.ActualActual.ISDA),
        DayCount.ACT_ACT_ICMA: lambda: ql.ActualActual(ql.ActualActual.ISMA, sched),
        DayCount.THIRTY_360_US: lambda: ql.Thirty360(ql.Thirty360.USA),
        DayCount.THIRTY_E_360: lambda: ql.Thirty360(ql.Thirty360.European),
    }[dc]()


def _ql_bond(ts) -> tuple[ql.FixedRateBond, ql.DayCounter]:
    cal = CAL[ts.calendar]
    sched = ql.Schedule(
        _q(ts.issue_date),
        _q(ts.maturity_date),
        ql.Period(FREQ[ts.frequency]),
        cal,
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        ts.eom,
    )
    dc = _qdc(ts.day_count, sched)
    bond = ql.FixedRateBond(
        0, 100.0, sched, [ts.coupons[0].rate], dc, ql.Unadjusted, 100.0, _q(ts.issue_date), cal
    )
    return bond, dc


def _is_known_thirty360_31st(ts, settle: date) -> bool:
    """30/360 US on the 31st: see test_thirty360_us_31st_stub_convention_difference."""
    return ts.day_count is DayCount.THIRTY_360_US and settle.day == 31


def _check(ts, settle: date, y: float) -> None:
    if _is_known_thirty360_31st(ts, settle):
        return
    bond, dc = _ql_bond(ts)
    qs = _q(settle)
    ir = ql.InterestRate(y, dc, ql.Compounded, FREQ[ts.frequency])
    ours = price_book({ts.bond_id: ts}, [Request(ts.bond_id, settle, yield_=y)])[0]
    assert not ours.error, ours.error
    assert ours.accrued == pytest.approx(bond.accruedAmount(qs), abs=1e-9)
    assert ours.clean_price == pytest.approx(
        bond.cleanPrice(y, dc, ql.Compounded, FREQ[ts.frequency], qs), abs=1e-8
    )
    assert ours.mac_duration == pytest.approx(
        ql.BondFunctions.duration(bond, ir, ql.Duration.Macaulay, qs), rel=1e-9
    )
    assert ours.mod_duration == pytest.approx(
        ql.BondFunctions.duration(bond, ir, ql.Duration.Modified, qs), rel=1e-9
    )
    assert ours.convexity == pytest.approx(ql.BondFunctions.convexity(bond, ir, qs), rel=1e-9)
    back = price_book({ts.bond_id: ts}, [Request(ts.bond_id, settle, clean_price=ours.clean_price)])[0]
    assert back.ytm == pytest.approx(y, abs=1e-10)
    assert back.ytm == pytest.approx(
        bond.bondYield(
            ql.BondPrice(ours.clean_price, ql.BondPrice.Clean), dc, ql.Compounded, FREQ[ts.frequency], qs
        ),
        abs=1e-9,
    )


@pytest.mark.parametrize("dc", [DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_US, DayCount.THIRTY_E_360])
@pytest.mark.parametrize("freq", [1, 2, 4])
def test_regular_bonds_across_settlements(dc: DayCount, freq: int) -> None:
    ts = make_ts(day_count=dc, frequency=freq, calendar="TARGET", bdc="MODIFIED_FOLLOWING")
    for k in range(0, 3000, 137):
        settle = ts.issue_date + timedelta(days=k)
        if settle < ts.maturity_date:
            _check(ts, settle, 0.041)


@pytest.mark.parametrize(
    ("issue", "maturity", "eom"),
    [
        (date(2021, 3, 9), date(2031, 1, 15), True),  # short first stub
        (date(2021, 1, 15), date(2030, 11, 3), True),  # short last-end alignment
        (date(2020, 2, 29), date(2030, 8, 31), True),  # month-end rolls
        (date(2020, 1, 31), date(2028, 7, 31), False),
    ],
)
def test_stubs_and_month_end(issue: date, maturity: date, eom: bool) -> None:
    ts = make_ts(
        issue_date=issue,
        maturity_date=maturity,
        coupons=(CouponStep(from_date=issue, rate=0.06),),
        eom=eom,
        calendar="US_GOVT",
        bdc="FOLLOWING",
    )
    d = issue
    while d < maturity:
        _check(ts, d, 0.05)
        d += timedelta(days=97)


def test_randomised_book_matches_quantlib() -> None:
    rng = random.Random(7)
    dcs = [DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_US, DayCount.THIRTY_E_360]
    for i in range(60):
        issue = date(2015, 1, 1) + timedelta(days=rng.randrange(0, 3000))
        maturity = issue + timedelta(days=rng.randrange(400, 9000))
        ts = make_ts(
            bond_id=f"R{i}",
            issue_date=issue,
            maturity_date=maturity,
            coupons=(CouponStep(from_date=issue, rate=rng.uniform(0.0, 0.12)),),
            frequency=rng.choice([1, 2, 4]),
            day_count=rng.choice(dcs),
            calendar=rng.choice(["WEEKEND", "TARGET", "US_GOVT"]),
            bdc=rng.choice(["FOLLOWING", "MODIFIED_FOLLOWING", "PRECEDING", "UNADJUSTED"]),
            eom=rng.random() < 0.5,
        )
        settle = issue + timedelta(days=rng.randrange(0, max(1, (maturity - issue).days - 1)))
        _check(ts, settle, rng.uniform(0.005, 0.15))


def test_thirty360_us_31st_stub_convention_difference() -> None:
    """Documented, quantified convention difference (not absorbed into the other tolerances).

    Settling on the 31st under 30/360 US, this engine takes the stub as days(settle -> next coupon)/360
    = 225/360 (the street DSC/E form).  QuantLib takes 1 - accrued/period = 1 - 136/360 = 224/360,
    because 30/360 US counts May 31 as day 30 going forward but as day 31 going back.  One 30/360 day
    of discounting is about 1e-4 of price here, and only on these dates.
    """
    ts = make_ts(day_count=DayCount.THIRTY_360_US, frequency=1, calendar="TARGET")
    settle, y = date(2020, 5, 31), 0.041
    bond, dc = _ql_bond(ts)
    q = bond.cleanPrice(y, dc, ql.Compounded, 1, _q(settle))
    ours = price_book({"T": ts}, [Request("T", settle, yield_=y)])[0].clean_price
    assert 0.0 < abs(ours - q) < 2e-4 * q
    assert ours < q  # a longer stub discounts more


@pytest.mark.parametrize("ex_days", [3, 7])
def test_ex_coupon_accrued_and_price_match_quantlib(ex_days: int) -> None:
    """Ex-coupon period counted in business days before the payment date, as for UK gilts."""
    ts = make_ts(calendar="WEEKEND", bdc="UNADJUSTED", ex_coupon_days=ex_days)
    cal = CAL["WEEKEND"]
    sched = ql.Schedule(
        _q(ts.issue_date), _q(ts.maturity_date), ql.Period(ql.Semiannual), cal,
        ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, ts.eom,
    )  # fmt: skip
    dc = ql.ActualActual(ql.ActualActual.ISMA, sched)
    bond = ql.FixedRateBond(
        0, 100.0, sched, [ts.coupons[0].rate], dc, ql.Unadjusted, 100.0, _q(ts.issue_date), cal,
        ql.Period(ex_days, ql.Days), cal, ql.Preceding, False,
    )  # fmt: skip
    seen_ex = False
    d = date(2024, 5, 1)
    while d < date(2024, 8, 1):
        qs = _q(d)
        ours = price_book({"T": ts}, [Request("T", d, yield_=0.05)])[0]
        assert ours.accrued == pytest.approx(bond.accruedAmount(qs), abs=1e-9), d
        assert ours.clean_price == pytest.approx(
            bond.cleanPrice(0.05, dc, ql.Compounded, ql.Semiannual, qs), abs=1e-8
        ), d
        seen_ex |= ours.accrued < 0
        d += timedelta(days=1)
    assert seen_ex
