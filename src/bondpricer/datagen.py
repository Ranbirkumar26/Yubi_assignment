"""Seeded synthetic market generator.

Used for sample data and for out-of-sample validation (a different seed gives a
different book).  Prices are produced by *inverting the engine at a known true
yield*, so the pricing path can be validated end to end by recovering that
yield.  The generator is never imported by the pricing code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from bondpricer.conventions.daycount import DayCount
from bondpricer.engine import Request, price_book
from bondpricer.instruments.fixed import AmortStep, CallStep, CouponStep, TermSheet
from bondpricer.instruments.schedule import add_months, build_schedule
from bondpricer.market.curve import Curve
from bondpricer.types import Row

_DAY_COUNTS = [DayCount.ACT_ACT_ICMA] * 4 + [
    DayCount.ACT_ACT_ISDA,
    DayCount.ACT_365F,
    DayCount.ACT_360,
    DayCount.THIRTY_360_US,
    DayCount.THIRTY_E_360,
    DayCount.THIRTY_E_360_ISDA,
]
_BDCS = ["MODIFIED_FOLLOWING", "FOLLOWING", "PRECEDING", "UNADJUSTED"]
_FREQS = [1, 2, 2, 2, 4, 12]
VALUATION_DATE = date(2026, 1, 15)
CURVE_TENORS = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]
CURVE_PAR = [0.052, 0.0525, 0.0535, 0.0545, 0.055, 0.0565, 0.058, 0.060, 0.0615, 0.062, 0.0625]


@dataclass(frozen=True)
class Dataset:
    termsheets: list[TermSheet]
    quotes: list[Row]  # bond_id, settlement_date, mid_clean_price
    truth: list[Row]  # bond_id, true_yield (validation only)
    rfq: list[Row]
    true_elasticity: float


def _make_termsheet(rng: np.random.Generator, i: int) -> TermSheet:
    issue = date(2018, 1, 1) + timedelta(days=int(rng.integers(0, 365 * 8)))
    months = int(rng.integers(12, 300))
    maturity = add_months(issue, months)
    if rng.random() < 0.25:
        maturity += timedelta(days=int(rng.integers(1, 60)))  # off-grid issue -> stub
    freq = int(rng.choice(_FREQS))
    kind = rng.random()
    rate = 0.0 if kind < 0.1 else round(float(rng.uniform(0.03, 0.12)) / 0.00125) * 0.00125
    coupons = [CouponStep(from_date=issue, rate=rate)]
    if 0.1 <= kind < 0.2:
        coupons.append(CouponStep(from_date=add_months(issue, 36), rate=rate + 0.01))
    base = TermSheet(
        bond_id=f"B{i:05d}",
        issue_date=issue,
        maturity_date=maturity,
        coupons=tuple(coupons),
        frequency=freq,
        day_count=_DAY_COUNTS[int(rng.integers(len(_DAY_COUNTS)))],
        bdc=_BDCS[int(rng.integers(len(_BDCS)))],
        calendar="IN_SAMPLE" if rng.random() < 0.5 else "WEEKEND",
        eom=bool(rng.random() < 0.5),
        first_stub="LONG" if rng.random() < 0.2 else "SHORT",
    )
    ends = [p.end for p in build_schedule(base).periods[:-1]]
    if len(ends) < 4:
        return base
    update: dict[str, Any] = {}
    if 0.2 <= kind < 0.3:
        picks = sorted(rng.choice(len(ends), size=3, replace=False))
        update["amortization"] = tuple(AmortStep(date=ends[int(k)], fraction=0.2) for k in picks)
    elif 0.3 <= kind < 0.45:
        picks = sorted(rng.choice(len(ends), size=2, replace=False))
        update["calls"] = tuple(
            CallStep(date=ends[int(k)], price=float(rng.choice([100.0, 101.0, 102.5]))) for k in picks
        )
    return base.model_copy(update=update) if update else base


def generate(seed: int, n_bonds: int, n_rfq: int, true_elasticity: float = -150.0) -> Dataset:
    rng = np.random.default_rng(seed)
    tss = [_make_termsheet(rng, i) for i in range(n_bonds)]
    curve = Curve.from_par_quotes(VALUATION_DATE, CURVE_TENORS, CURVE_PAR)
    book = {t.bond_id: t for t in tss}
    reqs, true_y = [], []
    for ts in tss:
        lo = max(ts.issue_date, VALUATION_DATE - timedelta(days=365))
        hi = ts.maturity_date - timedelta(days=30)
        if hi <= lo:
            lo = ts.issue_date
        span = max((hi - lo).days, 1)
        settle = lo + timedelta(days=int(rng.integers(0, span)))
        tenor = max((ts.maturity_date - settle).days / 365.0, 0.25)
        y = float(curve.zero_rate(min(tenor, 30.0)) + rng.uniform(0.003, 0.06))
        true_y.append(y)
        reqs.append(Request(ts.bond_id, settle, yield_=y))
    priced = price_book(book, reqs)
    quotes: list[Row] = []
    truth: list[Row] = []
    for r, y in zip(priced, true_y, strict=True):
        if r.error:
            continue
        quotes.append(
            {
                "bond_id": r.bond_id,
                "settlement_date": r.settlement.isoformat(),
                "mid_clean_price": r.price_to_worst,
            }
        )
        truth.append({"bond_id": r.bond_id, "true_yield": y})
    rfq: list[Row] = []
    for _ in range(n_rfq):
        q = quotes[int(rng.integers(len(quotes)))]
        markup = float(rng.uniform(-10, 80)) * 1e-4
        quantity = 5e6 * (1.0 + markup) ** true_elasticity * float(np.exp(rng.normal(0, 0.4)))
        rfq.append(
            {
                "bond_id": q["bond_id"],
                "mid_clean_price": q["mid_clean_price"],
                "quote_clean_price": q["mid_clean_price"] * (1.0 + markup),
                "quantity": quantity,
            }
        )
    return Dataset(tss, quotes, truth, rfq, true_elasticity)


def curve_rows() -> list[Row]:
    return [{"tenor_years": t, "par_rate": r} for t, r in zip(CURVE_TENORS, CURVE_PAR, strict=True)]


def write_dataset(ds: Dataset, out: Path) -> None:
    from bondpricer.io import write_csv  # local import keeps the generator free of engine-side coupling

    out.mkdir(parents=True, exist_ok=True)
    (out / "termsheets.json").write_text(
        json.dumps([json.loads(t.model_dump_json()) for t in ds.termsheets], indent=1)
    )
    write_csv(out / "quotes.csv", ds.quotes)
    write_csv(out / "curve_quotes.csv", curve_rows())
    write_csv(out / "rfq_trades.csv", ds.rfq)
    write_csv(out / "truth.csv", ds.truth)
    (out / "truth_elasticity.json").write_text(json.dumps({"elasticity": ds.true_elasticity}))
