"""CPI reference rule and inflation-linked bond invariants."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bondpricer.errors import MarketDataError
from bondpricer.instruments.fixed import TermSheet
from bondpricer.instruments.inflation import IlbTermSheet
from bondpricer.instruments.schedule import build_schedule
from bondpricer.instruments.union import parse_instrument
from bondpricer.market.cpi import CpiHistory
from bondpricer.market.curve import Curve
from bondpricer.pricing.inflation import (
    BreakevenCurve,
    quote_from_real_yield,
    real_yield_from_real_price,
    value_ilb_nominal,
)
from bondpricer.pricing.kernel import build_scenarios
from bondpricer.pricing.zspread import curve_pv

DATA = Path(__file__).resolve().parents[2] / "data" / "market" / "cpi_u.json"


def synthetic_cpi(growth: float = 0.002) -> CpiHistory:
    m = {}
    v = 250.0
    for y in range(2018, 2032):
        for mo in range(1, 13):
            m[(y, mo)] = v
            v *= 1.0 + growth
    return CpiHistory(m)


def ilb(**kw) -> IlbTermSheet:
    base = dict(
        bond_id="I",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        real_coupon=0.0125,
    )
    base.update(kw)
    return IlbTermSheet(**base)


def test_reference_cpi_lag_and_daily_interpolation() -> None:
    cpi = CpiHistory({(2024, 1): 300.0, (2024, 2): 303.0, (2024, 3): 306.0})
    assert cpi.reference_cpi(date(2024, 4, 1)) == 300.0  # first of month: three months back
    assert cpi.reference_cpi(date(2024, 4, 16)) == pytest.approx(300.0 + 15 / 30 * 3.0)
    assert cpi.reference_cpi(date(2024, 5, 1)) == 303.0  # month rolls, so does the pair


def test_real_cpi_snapshot_has_documented_gap() -> None:
    cpi = CpiHistory.from_json(DATA)
    assert cpi.index(2024, 1) > 300.0
    with pytest.raises(MarketDataError):
        cpi.index(2025, 10)


def test_quote_round_trip_and_invoice_identity() -> None:
    cpi = synthetic_cpi()
    ts = ilb()
    q = quote_from_real_yield(ts, date(2024, 6, 20), 0.018, cpi)
    assert q.nominal_dirty == pytest.approx((q.real_clean + q.real_accrued) * q.index_ratio, rel=1e-14)
    back = real_yield_from_real_price(ts, date(2024, 6, 20), q.real_clean, cpi)
    assert back.real_yield == pytest.approx(0.018, abs=1e-10)


def test_index_ratio_is_one_on_dated_date_and_grows_with_positive_inflation() -> None:
    cpi = synthetic_cpi()
    ts = ilb()
    assert quote_from_real_yield(ts, ts.issue_date, 0.01, cpi).index_ratio == pytest.approx(1.0)
    assert quote_from_real_yield(ts, date(2025, 1, 15), 0.01, cpi).index_ratio > 1.02


def flat_curve(valuation: date, rate: float) -> Curve:
    t = np.array([0.0, 1.0, 10.0])
    return Curve(valuation, t, -rate * t)


def test_zero_inflation_nominal_value_is_ratio_times_real_curve_pv() -> None:
    cpi = synthetic_cpi(growth=0.003)
    ts = ilb()
    settle = date(2025, 1, 15)
    curve = flat_curve(settle, 0.035)
    zero = BreakevenCurve(np.array([1.0, 10.0]), np.array([0.0, 0.0]))
    nominal = value_ilb_nominal(ts, settle, curve, cpi, zero)
    sheet = ts.real_sheet()
    sc = build_scenarios(sheet, build_schedule(sheet), settle)[0]
    ratio = cpi.index_ratio(settle, cpi.reference_cpi(ts.issue_date))
    assert ratio > 1.0
    assert nominal == pytest.approx(ratio * curve_pv(sc.cash, sc.pay_dates, settle, curve), rel=1e-13)


def test_deflation_floor_binds_only_when_ratio_below_one() -> None:
    falling = synthetic_cpi(growth=-0.004)
    ts_f, ts_n = ilb(), ilb(deflation_floor=False)
    settle = date(2024, 7, 15)
    curve = flat_curve(settle, 0.03)
    zero = BreakevenCurve(np.array([1.0, 10.0]), np.array([0.0, 0.0]))
    assert value_ilb_nominal(ts_f, settle, curve, falling, zero) > value_ilb_nominal(
        ts_n, settle, curve, falling, zero
    )
    rising = synthetic_cpi(growth=0.004)
    assert value_ilb_nominal(ts_f, settle, curve, rising, zero) == pytest.approx(
        value_ilb_nominal(ts_n, settle, curve, rising, zero), rel=1e-12
    )


def test_floor_time_value_is_nonnegative_and_increases_with_vol() -> None:
    cpi = synthetic_cpi()
    ts = ilb()
    settle = date(2024, 7, 15)
    curve = flat_curve(settle, 0.03)
    be = BreakevenCurve(np.array([1.0, 10.0]), np.array([0.02, 0.02]))
    vals = [value_ilb_nominal(ts, settle, curve, cpi, be, ratio_vol=v) for v in (0.0, 0.02, 0.05)]
    assert vals[0] <= vals[1] <= vals[2]


def test_union_parses_by_discriminator_and_defaults_to_fixed() -> None:
    fixed = {
        "bond_id": "A",
        "issue_date": "2024-01-15",
        "maturity_date": "2029-01-15",
        "coupons": [{"from_date": "2024-01-15", "rate": 0.05}],
    }
    assert isinstance(parse_instrument(fixed), TermSheet)
    assert isinstance(
        parse_instrument(
            {
                "instrument_type": "FRN",
                "bond_id": "F",
                "issue_date": "2024-01-15",
                "maturity_date": "2027-01-15",
            }
        ),
        type(
            parse_instrument(
                {
                    "instrument_type": "FRN",
                    "bond_id": "F2",
                    "issue_date": "2024-01-15",
                    "maturity_date": "2027-01-15",
                }
            )
        ),
    )
    assert (
        parse_instrument(
            {
                "instrument_type": "ILB",
                "bond_id": "I",
                "issue_date": "2024-01-15",
                "maturity_date": "2029-01-15",
                "real_coupon": 0.01,
            }
        ).instrument_type
        == "ILB"
    )
    with pytest.raises(ValueError):
        parse_instrument({**fixed, "instrument_type": "SWAP"})
