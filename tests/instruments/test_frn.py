"""FRN invariants: par at reset, cap/floor ordering, put-call parity, margin round trip."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from bondpricer.errors import MarketDataError
from bondpricer.instruments.frn import FrnTermSheet
from bondpricer.market.curve import Curve
from bondpricer.pricing import bachelier
from bondpricer.pricing.frn import flat_index_margin, required_margin, value_frn

VAL = date(2024, 1, 15)


def flat_curve(rate: float, valuation: date = VAL) -> Curve:
    t = np.array([0.0, 1.0, 5.0, 12.0])
    return Curve(valuation, t, -rate * t)


def frn(**kw) -> FrnTermSheet:
    base = dict(
        bond_id="F",
        issue_date=VAL,
        maturity_date=date(2029, 1, 15),
        frequency=4,
        bdc="UNADJUSTED",
        calendar="WEEKEND",
        eom=False,
    )
    base.update(kw)
    return FrnTermSheet(**base)


def test_zero_spread_frn_is_par_on_a_reset_date_single_curve() -> None:
    curve = flat_curve(0.04)
    v = value_frn(frn(), VAL, curve)
    assert v.clean == pytest.approx(100.0, abs=1e-9)
    assert v.accrued == 0.0


def test_par_holds_on_a_later_reset_date_under_a_steep_curve() -> None:
    t = np.array([0.0, 1.0, 3.0, 8.0])
    curve = Curve(VAL, t, -np.array([0.0, 0.03, 0.12, 0.40]))
    for settle in (date(2024, 4, 15), date(2025, 7, 15)):
        assert value_frn(frn(), settle, curve).clean == pytest.approx(100.0, abs=1e-8)


def test_spread_adds_a_positive_annuity() -> None:
    curve = flat_curve(0.04)
    base = value_frn(frn(), VAL, curve).dirty
    wide = value_frn(frn(spread=0.01), VAL, curve).dirty
    # 1% of face a year for 5 years, discounted: strictly between 1x and 5x of the discounted annuity
    assert 4.0 < wide - base < 5.0


def test_cap_lowers_and_floor_raises_value_and_vol_increases_both_effects() -> None:
    curve = flat_curve(0.04)
    plain = value_frn(frn(), VAL, curve, normal_vol=0.01).dirty
    capped = value_frn(frn(cap=0.045), VAL, curve, normal_vol=0.01).dirty
    floored = value_frn(frn(floor=0.04), VAL, curve, normal_vol=0.01).dirty
    assert capped < plain < floored
    capped_hi_vol = value_frn(frn(cap=0.045), VAL, curve, normal_vol=0.02).dirty
    assert capped_hi_vol < capped


def test_zero_vol_cap_equals_intrinsic_clamp() -> None:
    curve = flat_curve(0.06)
    v = value_frn(frn(cap=0.05), VAL, curve, normal_vol=0.0)
    assert np.all(v.coupon_rates <= 0.05 + 1e-15)
    assert v.coupon_rates[0] == pytest.approx(0.05)


def test_known_fixing_is_required_and_used() -> None:
    curve = flat_curve(0.04)
    settle = date(2024, 2, 15)  # inside the first period, whose fixing date (VAL) is in the past
    later = flat_curve(0.04, valuation=settle)
    with pytest.raises(MarketDataError):
        value_frn(frn(), settle, later)
    v = value_frn(frn(), settle, later, fixings={VAL: 0.05})
    assert v.coupon_rates[0] == pytest.approx(0.05)
    assert v.projected[0] is False and all(v.projected[1:])
    assert v.accrued > 0.0
    _ = curve


@pytest.mark.parametrize("forward", [-0.01, 0.0, 0.03])
@pytest.mark.parametrize("strike", [-0.005, 0.02])
@pytest.mark.parametrize("std", [0.0, 0.004, 0.02])
def test_bachelier_put_call_parity_and_bounds(forward: float, strike: float, std: float) -> None:
    c, p = bachelier.call(forward, strike, std), bachelier.put(forward, strike, std)
    assert c - p == pytest.approx(forward - strike, abs=1e-15)
    assert c >= max(forward - strike, 0.0) - 1e-15 and p >= max(strike - forward, 0.0) - 1e-15


def test_required_margin_round_trips_with_and_without_options() -> None:
    curve = flat_curve(0.04)
    for ts in (frn(spread=0.005), frn(spread=0.005, cap=0.06, floor=0.01)):
        target = value_frn(ts, VAL, curve, normal_vol=0.008, margin=0.0123).clean
        assert required_margin(ts, VAL, target, curve, normal_vol=0.008) == pytest.approx(0.0123, abs=1e-10)


def test_flat_index_margin_is_zero_at_par_with_zero_spread() -> None:
    ts = frn(day_count="ACT_ACT_ICMA", spread=0.0)
    assert flat_index_margin(ts, VAL, 100.0, 0.04) == pytest.approx(0.0, abs=1e-10)
    # a discount price implies a positive margin, a premium a negative one
    assert flat_index_margin(ts, VAL, 99.0, 0.04) > 0.0 > flat_index_margin(ts, VAL, 101.0, 0.04)
