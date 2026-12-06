"""Property-based invariants: these must hold for any valid bond, not sample data."""

from datetime import date, timedelta

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from bondpricer.conventions.calendars import BusinessDayConvention
from bondpricer.conventions.daycount import DayCount
from bondpricer.engine import Request, price_book
from bondpricer.instruments.fixed import AmortStep, CallStep, CouponStep, TermSheet
from bondpricer.instruments.schedule import add_months, build_schedule
from bondpricer.pricing.kernel import build_scenarios

SET = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@st.composite
def bonds(draw, with_options=False):
    issue = date(2015, 1, 1) + timedelta(days=draw(st.integers(0, 4000)))
    months = draw(st.integers(12, 240))
    maturity = add_months(issue, months) + timedelta(days=draw(st.integers(0, 40)))
    freq = draw(st.sampled_from([1, 2, 4, 12]))
    rate = draw(st.sampled_from([0.0, 0.02, 0.0575, 0.09, 0.14]))
    base = dict(
        bond_id="P",
        issue_date=issue,
        maturity_date=maturity,
        coupons=(CouponStep(from_date=issue, rate=rate),),
        frequency=freq,
        day_count=draw(st.sampled_from(list(DayCount))),
        bdc=draw(st.sampled_from(list(BusinessDayConvention))),
        calendar=draw(st.sampled_from(["WEEKEND", "IN_SAMPLE", "NONE"])),
        eom=draw(st.booleans()),
    )
    ts = TermSheet(**base)
    if with_options:
        ends = [p.end for p in build_schedule(ts).periods[:-1]]
        if len(ends) >= 4:
            k = draw(st.lists(st.integers(0, len(ends) - 1), min_size=1, max_size=2, unique=True))
            ts = ts.model_copy(
                update={
                    "calls": tuple(
                        CallStep(date=ends[i], price=draw(st.sampled_from([100.0, 103.0]))) for i in sorted(k)
                    )
                }
            )
    return ts


@st.composite
def bond_and_settle(draw, **kw):
    ts = draw(bonds(**kw))
    span = (ts.maturity_date - ts.issue_date).days - 2
    return ts, ts.issue_date + timedelta(days=draw(st.integers(0, span)))


def px(ts, settle, **kw):
    r = price_book({ts.bond_id: ts}, [Request(ts.bond_id, settle, **kw)])[0]
    assert not r.error, r.error
    return r


@SET
@given(bond_and_settle(), st.floats(-0.02, 0.4))
def test_price_yield_roundtrip(bs, y):
    ts, s = bs
    p = px(ts, s, yield_=y)
    back = px(ts, s, clean_price=p.clean_price)
    assert back.ytm == pytest.approx(y, abs=1e-9)


@SET
@given(bond_and_settle(), st.floats(0.0, 0.3), st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_and_convex(bs, y, dy):
    ts, s = bs
    a, b = px(ts, s, yield_=y), px(ts, s, yield_=y + dy)
    assert b.dirty_price < a.dirty_price
    assert a.convexity > 0 and a.mod_duration > 0


@SET
@given(bond_and_settle(), st.floats(0.0, 0.3))
def test_dirty_equals_clean_plus_accrued_and_accrued_bounded(bs, y):
    ts, s = bs
    r = px(ts, s, yield_=y)
    assert r.dirty_price == pytest.approx(r.clean_price + r.accrued, rel=1e-13)
    period = max(p.rate for p in build_schedule(ts).periods) * 100
    assert -1e-12 <= r.accrued <= period * 2.0  # stub periods can exceed a regular coupon, never 2x


@SET
@given(bond_and_settle(), st.floats(0.0, 0.3))
def test_dirty_equals_independent_discounting(bs, y):
    ts, s = bs
    r = px(ts, s, yield_=y)
    sc = build_scenarios(ts, build_schedule(ts), s)[0]
    total = sum(c / (1 + y / sc.freq) ** e for e, c in zip(sc.expo, sc.cash, strict=True))
    assert r.dirty_price == pytest.approx(total, rel=1e-11)


@SET
@given(bonds())
def test_par_on_coupon_date_when_yield_equals_coupon(ts):
    ts = ts.model_copy(update={"day_count": DayCount.ACT_ACT_ICMA})
    sched = build_schedule(ts)
    grid = set(sched.grid)
    regular = [p for p in sched.periods if p.start in grid]
    assume(regular)
    p0 = regular[0]
    # ICMA full periods are exactly 1/f, so a bond priced at yield == coupon on a
    # regular coupon date is exactly par (stubs only ever sit at the front).
    r = px(ts, p0.start, yield_=p0.rate)
    assert r.clean_price == pytest.approx(100.0, abs=1e-8)


@SET
@given(bond_and_settle(), st.floats(0.01, 0.2))
def test_analytic_dv01_matches_finite_difference(bs, y):
    ts, s = bs
    r = px(ts, s, yield_=y)
    h = 1e-6
    fd = (px(ts, s, yield_=y - h).dirty_price - px(ts, s, yield_=y + h).dirty_price) / (2 * h) * 1e-4
    assert r.dv01 == pytest.approx(fd, rel=1e-6, abs=1e-12)


@SET
@given(bond_and_settle(with_options=True), st.floats(0.0, 0.3))
def test_price_to_worst_never_exceeds_price_to_maturity(bs, y):
    ts, s = bs
    r = px(ts, s, yield_=y)
    assert r.price_to_worst <= r.clean_price + 1e-12


@SET
@given(bond_and_settle(with_options=True), st.floats(0.01, 0.2))
def test_ytw_is_min_over_scenarios(bs, y):
    ts, s = bs
    p = px(ts, s, yield_=y)
    back = px(ts, s, clean_price=p.price_to_worst)
    assert back.ytw == pytest.approx(y, abs=1e-8)
    assert back.ytw <= back.ytm + 1e-12


@SET
@given(bond_and_settle(), st.floats(0.0, 0.3))
def test_deterministic_and_batch_composition_independent(bs, y):
    ts, s = bs
    single = px(ts, s, yield_=y)
    other = make_other()
    mixed = price_book(
        {ts.bond_id: ts, "O": other},
        [
            Request("O", date(2024, 1, 15), yield_=0.07),
            Request(ts.bond_id, s, yield_=y),
            Request("O", date(2024, 6, 1), yield_=0.02),
        ],
    )[1]
    again = px(ts, s, yield_=y)
    for f in ("dirty_price", "clean_price", "mod_duration", "convexity", "dv01"):
        assert getattr(single, f) == getattr(mixed, f) == getattr(again, f)  # bitwise


def make_other() -> TermSheet:
    # Long, wide row so the shared batch is padded far beyond the property-test bond.
    return TermSheet(
        bond_id="O",
        issue_date=date(2020, 1, 15),
        maturity_date=date(2090, 1, 15),
        coupons=(CouponStep(from_date=date(2020, 1, 15), rate=0.05),),
        frequency=12,
    )


@SET
@given(st.lists(st.floats(0.01, 0.9), min_size=1, max_size=4, unique=True).filter(lambda xs: sum(xs) < 0.99))
def test_amortization_principal_sums_to_face(fracs):
    issue, mat = date(2020, 1, 15), date(2032, 1, 15)
    ends = [date(2020 + (i + 1), 1, 15) for i in range(len(fracs))]
    ts = TermSheet(
        bond_id="A",
        issue_date=issue,
        maturity_date=mat,
        coupons=(CouponStep(from_date=issue, rate=0.05),),
        frequency=1,
        amortization=tuple(AmortStep(date=d, fraction=f) for d, f in zip(ends, fracs, strict=True)),
    )
    s = build_schedule(ts)
    assert sum(p.amort for p in s.periods) == pytest.approx(1.0, abs=1e-12)
    out = 1.0
    for p in s.periods:
        assert p.outstanding == pytest.approx(out, abs=1e-12)
        out -= p.amort
    assert out == pytest.approx(0.0, abs=1e-12)
