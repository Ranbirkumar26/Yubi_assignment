from datetime import date

import numpy as np
import pytest

from bondpricer.instruments.schedule import build_schedule
from bondpricer.market.curve import Curve
from bondpricer.market.interpolation import InterpKind
from bondpricer.pricing.kernel import build_scenarios
from bondpricer.pricing.zspread import curve_pv, solve_zspread
from bondpricer.risk.sensitivities import DEFAULT_KEY_TENORS, key_rate_durations, tent_weights
from conftest import make_ts

VAL = date(2024, 1, 15)


def setup(kind=InterpKind.LOG_LINEAR_DF, **ts_kw):
    curve = Curve.from_par_quotes(VAL, [0.5, 1, 2, 5, 10, 30], [0.04, 0.042, 0.045, 0.05, 0.052, 0.054], kind)
    ts = make_ts(issue_date=VAL, maturity_date=date(2034, 1, 15), bdc="UNADJUSTED", **ts_kw)
    sc = build_scenarios(ts, build_schedule(ts), VAL)[0]
    return curve, sc


def test_tent_weights_form_a_partition_of_unity():
    t = np.linspace(0.0, 60.0, 5001)
    total = sum(tent_weights(t, DEFAULT_KEY_TENORS, k) for k in range(len(DEFAULT_KEY_TENORS)))
    assert np.allclose(total, 1.0, atol=1e-14)


@pytest.mark.parametrize("kind", list(InterpKind))
def test_krd_sum_equals_effective_duration(kind):
    curve, sc = setup(kind)
    dirty = curve_pv(sc.cash, sc.pay_dates, VAL, curve, 0.012)
    r = key_rate_durations(sc.cash, sc.pay_dates, VAL, curve, 0.012)
    assert r.dirty_price == pytest.approx(dirty, rel=1e-14)
    assert float(r.krd.sum()) == pytest.approx(r.effective_duration, rel=1e-6)


def test_krd_concentrates_at_maturity_for_zero_coupon():
    curve, sc = setup(coupons=({"from_date": VAL, "rate": 0.0},))
    r = key_rate_durations(sc.cash, sc.pay_dates, VAL, curve, 0.0)
    assert r.krd[DEFAULT_KEY_TENORS.index(10.0)] > 0.99 * r.effective_duration
    assert r.effective_duration == pytest.approx(10.0, rel=1e-3)
    assert r.effective_convexity > 0


def test_effective_duration_close_to_modified_duration_when_curve_is_flat():
    flat = Curve(VAL, np.array([0, 1, 30.0]), -0.05 * np.array([0, 1, 30.0]))
    ts = make_ts(issue_date=VAL, maturity_date=date(2034, 1, 15), bdc="UNADJUSTED")
    sc = build_scenarios(ts, build_schedule(ts), VAL)[0]
    r = key_rate_durations(sc.cash, sc.pay_dates, VAL, flat, 0.0)
    # continuous-compounding effective duration is the cash-flow weighted time
    t = np.array([(d - VAL).days / 365.0 for d in sc.pay_dates])
    pv = sc.cash * np.exp(-0.05 * t)
    assert r.effective_duration == pytest.approx(float(np.sum(t * pv) / np.sum(pv)), rel=1e-6)


def test_zspread_solver_inverts_pricing():
    curve, sc = setup()
    for z in (-0.01, 0.0, 0.02):
        dirty = curve_pv(sc.cash, sc.pay_dates, VAL, curve, z)
        zs, ok = solve_zspread([sc.cash], [sc.pay_dates], [VAL], np.array([dirty]), curve)
        assert ok[0] and zs[0] == pytest.approx(z, abs=1e-12)
