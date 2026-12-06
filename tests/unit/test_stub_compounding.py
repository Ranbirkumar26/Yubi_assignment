"""SIMPLE (Treasury) versus COMPOUND (street) discounting of the fractional first period."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from bondpricer.engine import Request, price_book
from bondpricer.instruments.schedule import build_schedule
from bondpricer.pricing.kernel import build_scenarios, evaluate, pad_rows
from bondpricer.reference import dirty_price_simple
from conftest import make_ts


def _rows(stub: str, settle: date):
    ts = make_ts(stub_compounding=stub)
    return pad_rows(build_scenarios(ts, build_schedule(ts), settle)[:1]), ts


@pytest.mark.parametrize("settle", [date(2020, 1, 15), date(2024, 7, 15)])
def test_modes_agree_on_coupon_dates(settle: date) -> None:
    ys = np.array([0.03])
    simple, _ = _rows("SIMPLE", settle)
    comp, _ = _rows("COMPOUND", settle)
    assert evaluate(ys, simple).dirty[0] == pytest.approx(evaluate(ys, comp).dirty[0], rel=1e-14)


def test_modes_differ_inside_a_period_and_simple_is_higher_for_positive_yield() -> None:
    ys = np.array([0.06])
    settle = date(2024, 9, 15)  # two months into the period, 0 < w < 1
    simple, _ = _rows("SIMPLE", settle)
    comp, _ = _rows("COMPOUND", settle)
    # (1+y/f)^w <= 1 + w*y/f for w in [0,1] by Bernoulli, so simple discounts more.
    assert evaluate(ys, simple).dirty[0] < evaluate(ys, comp).dirty[0]


def test_simple_matches_independent_reference_formula() -> None:
    settle = date(2024, 9, 15)
    rows, ts = _rows("SIMPLE", settle)
    sc = build_scenarios(ts, build_schedule(ts), settle)[0]
    y = 0.047
    got = evaluate(np.array([y]), rows).dirty[0]
    assert got == pytest.approx(
        dirty_price_simple(y, sc.freq, sc.simple_w, list(sc.expo), list(sc.cash)), rel=1e-13
    )


def test_analytic_derivatives_match_finite_differences() -> None:
    rows, _ = _rows("SIMPLE", date(2024, 9, 28))
    y, h = 0.05, 1e-5
    k = evaluate(np.array([y]), rows)
    up, dn = evaluate(np.array([y + h]), rows), evaluate(np.array([y - h]), rows)
    assert k.d1[0] == pytest.approx((up.dirty[0] - dn.dirty[0]) / (2 * h), rel=1e-7)
    assert k.d2[0] == pytest.approx((up.dirty[0] - 2 * k.dirty[0] + dn.dirty[0]) / h**2, rel=1e-4)


def test_round_trip_through_engine_and_price_is_monotone_in_yield() -> None:
    ts = make_ts(stub_compounding="SIMPLE")
    settle = date(2024, 9, 28)
    prices = [
        price_book({"T": ts}, [Request("T", settle, yield_=y)])[0].clean_price
        for y in (0.02, 0.04, 0.06, 0.08)
    ]
    assert all(a > b for a, b in zip(prices, prices[1:], strict=False))
    r = price_book({"T": ts}, [Request("T", settle, clean_price=prices[2])])[0]
    assert r.ytm == pytest.approx(0.06, abs=1e-10)


def test_result_independent_of_batch_composition() -> None:
    ts_s, ts_c = make_ts(bond_id="S", stub_compounding="SIMPLE"), make_ts(bond_id="C")
    settle = date(2024, 9, 28)
    alone = price_book({"S": ts_s}, [Request("S", settle, yield_=0.05)])[0]
    mixed = price_book(
        {"S": ts_s, "C": ts_c}, [Request("C", settle, yield_=0.05), Request("S", settle, yield_=0.05)]
    )[1]
    assert alone.clean_price == mixed.clean_price
    assert alone.mod_duration == mixed.mod_duration
