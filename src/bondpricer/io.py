"""File loaders/writers. Decimal is used only here, to round published numbers
half-even without binary-float surprises; the numeric core stays float64."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

from bondpricer.engine import Request, Result
from bondpricer.instruments.fixed import TermSheet
from bondpricer.market.curve import Curve
from bondpricer.types import Row


def quantize(x: float, places: int) -> float:
    if x != x or x in (float("inf"), float("-inf")):
        return x
    return float(Decimal(x).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN))


def write_csv(path: Path, rows: list[Row]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[Row]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def load_termsheets(path: Path) -> dict[str, TermSheet]:
    raw = json.loads(path.read_text())
    book = {}
    for item in raw:
        ts = TermSheet.model_validate(item)
        if ts.bond_id in book:
            raise ValueError(f"duplicate bond_id {ts.bond_id}")
        book[ts.bond_id] = ts
    return book


def load_requests(path: Path) -> list[Request]:
    return [
        Request(
            r["bond_id"], date.fromisoformat(r["settlement_date"]), clean_price=float(r["mid_clean_price"])
        )
        for r in read_csv(path)
    ]


def load_curve(path: Path, valuation_date: date) -> Curve:
    rows = read_csv(path)
    return Curve.from_par_quotes(
        valuation_date, [float(r["tenor_years"]) for r in rows], [float(r["par_rate"]) for r in rows]
    )


_PLACES = {
    "clean_price": 6,
    "dirty_price": 6,
    "accrued": 6,
    "ytm": 8,
    "ytw": 8,
    "price_to_worst": 6,
    "mod_duration": 6,
    "mac_duration": 6,
    "convexity": 6,
    "dv01": 6,
    "price_yield_elasticity": 6,
    "z_spread_bps": 4,
}


def result_rows(results: list[Result]) -> list[Row]:
    rows = []
    for r in results:
        d = asdict(r)
        d["settlement"] = r.settlement.isoformat()
        for k, p in _PLACES.items():
            d[k] = quantize(d[k], p)
        rows.append(d)
    return rows
