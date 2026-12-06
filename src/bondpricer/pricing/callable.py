"""Callable and putable bond valuation on the Hull-White lattice, OAS and effective measures.

Scope and conventions:
* Settlement must equal the curve's valuation date; the lattice starts at settlement.
* Exercise dates are coupon period ends, evaluated at the payment date (calls and puts are
  Bermudan on those dates).  The exercise price is per 100 of balance outstanding after any
  scheduled amortisation, applied to the continuation value ex that date's coupon.
* Prices are dirty at settlement; clean subtracts the accrued from the shared scenario builder.
* OAS is a continuously compounded parallel shift of the zero curve applied before calibration, so
  at zero optionality it coincides with the Z-spread.  Notice periods are not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import cached_property

import numpy as np

from bondpricer.errors import ConvergenceError, PricingError
from bondpricer.instruments.fixed import TermSheet
from bondpricer.instruments.schedule import build_schedule
from bondpricer.market.curve import DiscountCurve
from bondpricer.pricing import backend
from bondpricer.pricing.hullwhite import Exercise, Lattice, time_grid
from bondpricer.pricing.kernel import build_scenarios
from bondpricer.risk.sensitivities import ShiftedCurve
from bondpricer.types import FloatArray

DEFAULT_STEPS_PER_YEAR = 48


@dataclass(frozen=True)
class OptionBondValue:
    dirty: float
    clean: float
    accrued: float
    straight_dirty: float  # same cash flows, no exercise rights, same OAS

    @property
    def option_value(self) -> float:
        """Value of the embedded options to the holder: positive for a put, negative for a call."""
        return self.dirty - self.straight_dirty


@dataclass(frozen=True)
class _Prepared:
    times: FloatArray
    a: float
    sigma: float
    cash: dict[int, float]
    exercise: dict[int, Exercise]
    accrued: float

    @cached_property
    def lattice(self) -> Lattice:
        """Python lattice, built only for the NumPy backend (the Rust one builds its own)."""
        return Lattice.build(self.times, self.a, self.sigma)


def _prepare(
    ts: TermSheet, settlement: date, curve: DiscountCurve, a: float, sigma: float, steps_per_year: int
) -> _Prepared:
    if curve.year_fraction(settlement) != 0.0:
        raise PricingError("lattice valuation requires settlement == curve valuation date")
    sched = build_schedule(ts)
    sc = build_scenarios(ts, sched, settlement)[0]
    first = next(i for i, p in enumerate(sched.periods) if p.end > settlement)
    rebase = sched.periods[first].outstanding

    pay_t = [curve.year_fraction(d) for d in sc.pay_dates]
    options: dict[float, Exercise] = {}
    by_end = {p.end: p for p in sched.periods}
    for steps_, is_call in ((ts.calls, True), (ts.puts, False)):
        for opt in steps_:
            if opt.date <= settlement:
                continue
            p = by_end[opt.date]
            balance = (p.outstanding - p.amort) / rebase
            options[curve.year_fraction(p.pay)] = Exercise(is_call, opt.price * balance)
    times, index = time_grid(pay_t + list(options), steps_per_year)
    cash: dict[int, float] = {}
    for t, c in zip(pay_t, sc.cash, strict=True):
        cash[index[t]] = cash.get(index[t], 0.0) + float(c)
    exercise = {index[t]: ex for t, ex in options.items()}
    return _Prepared(times, a, sigma, cash, exercise, sc.accrued)


def _shifted(curve: DiscountCurve, shift: float) -> DiscountCurve:
    return ShiftedCurve(curve, lambda t: np.full_like(t, shift))


def _value(prep: _Prepared, curve: DiscountCurve, shift: float) -> OptionBondValue:
    shifted = _shifted(curve, shift)
    if backend.active() == "rust":
        dirty, straight = backend.hw_value(
            prep.times, prep.a, prep.sigma, shifted.df(prep.times), prep.cash, prep.exercise
        )
    else:
        alpha = prep.lattice.calibrate(shifted.df)
        dirty = prep.lattice.price(alpha, prep.cash, prep.exercise)
        straight = prep.lattice.price(alpha, prep.cash)
    return OptionBondValue(dirty, dirty - prep.accrued, prep.accrued, straight)


def value_with_options(
    ts: TermSheet,
    settlement: date,
    curve: DiscountCurve,
    a: float,
    sigma: float,
    oas: float = 0.0,
    steps_per_year: int = DEFAULT_STEPS_PER_YEAR,
) -> OptionBondValue:
    return _value(_prepare(ts, settlement, curve, a, sigma, steps_per_year), curve, oas)


def solve_oas(
    ts: TermSheet,
    settlement: date,
    clean_price: float,
    curve: DiscountCurve,
    a: float,
    sigma: float,
    steps_per_year: int = DEFAULT_STEPS_PER_YEAR,
) -> float:
    """OAS (decimal) reproducing the clean price.  Price falls as OAS rises, so bisect."""
    prep = _prepare(ts, settlement, curve, a, sigma, steps_per_year)

    def gap(s: float) -> float:
        return _value(prep, curve, s).clean - clean_price

    lo, hi = -0.10, 0.60
    g_lo, g_hi = gap(lo), gap(hi)
    if g_lo < 0.0 or g_hi > 0.0:
        raise ConvergenceError(f"{ts.bond_id}: clean price {clean_price} outside the attainable OAS range")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if gap(mid) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14:
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class EffectiveMeasures:
    duration: float
    convexity: float
    dv01: float
    dirty: float


def effective_measures(
    ts: TermSheet,
    settlement: date,
    curve: DiscountCurve,
    a: float,
    sigma: float,
    oas: float,
    bump: float = 1e-4,
    steps_per_year: int = DEFAULT_STEPS_PER_YEAR,
) -> EffectiveMeasures:
    """Central-difference duration and convexity from parallel zero-rate bumps at fixed OAS.

    The lattice is recalibrated for each bumped curve (the exercise boundary moves with rates,
    which is what makes the measure effective rather than yield based).
    """
    prep = _prepare(ts, settlement, curve, a, sigma, steps_per_year)
    p0 = _value(prep, curve, oas).dirty
    up = _value(prep, curve, oas + bump).dirty
    dn = _value(prep, curve, oas - bump).dirty
    return EffectiveMeasures(
        duration=(dn - up) / (2.0 * p0 * bump),
        convexity=(up + dn - 2.0 * p0) / (p0 * bump * bump),
        dv01=(dn - up) / 2.0 * 1e-4 / bump,
        dirty=p0,
    )
