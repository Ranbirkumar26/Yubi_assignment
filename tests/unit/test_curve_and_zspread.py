from datetime import date

import numpy as np
import pytest

from bondpricer.engine import Request, price_book
from bondpricer.market.curve import Curve
from conftest import make_ts

VAL = date(2024, 1, 15)


def test_bootstrap_reprices_par_quotes():
    tenors = [0.5, 1, 2, 5, 10]
    par = [0.04, 0.042, 0.045, 0.05, 0.052]
    c = Curve.from_par_quotes(VAL, tenors, par)
    for T, r in zip(tenors, par, strict=True):
        pay = np.append(np.arange(0.5, T - 1e-9, 0.5), T)
        accr = np.diff(np.insert(pay, 0, 0.0))
        assert r * np.sum(accr * c.df(pay)) + c.df(np.array([T]))[0] == pytest.approx(1.0, abs=1e-12)


def test_discount_factors_positive_decreasing_and_flat_extrapolation():
    c = Curve.from_par_quotes(VAL, [1, 5, 10], [0.04, 0.05, 0.055])
    t = np.linspace(0.0, 40, 400)
    df = c.df(t)
    assert np.all(df > 0) and np.all(np.diff(df) < 0)
    assert c.zero_rate(20.0) == pytest.approx(c.zero_rate(10.0), rel=1e-12)


def test_bad_curve_inputs():
    with pytest.raises(ValueError):
        Curve.from_par_quotes(VAL, [5, 1], [0.04, 0.05])
    with pytest.raises(ValueError):
        Curve.from_par_quotes(VAL, [], [])


def test_zspread_zero_when_priced_off_curve_and_shift_recovers_spread():
    curve = Curve.from_par_quotes(VAL, [0.5, 1, 2, 5, 10], [0.04, 0.042, 0.045, 0.05, 0.052])
    ts = make_ts(issue_date=VAL, maturity_date=date(2029, 1, 15), bdc="UNADJUSTED")
    # Price the bond by discounting on the curve plus a known continuous spread.
    from bondpricer.instruments.schedule import build_schedule
    from bondpricer.pricing.kernel import build_scenarios

    sc = build_scenarios(ts, build_schedule(ts), VAL)[0]
    t = np.array([(d - VAL).days / 365.0 for d in sc.pay_dates])
    for z in (0.0, 0.0125):
        dirty = float(np.sum(sc.cash * curve.df(t) * np.exp(-z * t)))
        r = price_book({"T": ts}, [Request("T", VAL, clean_price=dirty - sc.accrued)], curve)[0]
        assert r.z_spread_bps == pytest.approx(z * 1e4, abs=1e-6)
