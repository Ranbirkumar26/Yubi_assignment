"""Batch pricing engine.

Flow: term sheet -> cached schedule -> redemption scenarios (maturity + each
call date) -> stack all scenario rows, sort by width, chunk -> one vectorised
kernel pass per chunk -> aggregate to one result per request.

Why scenario rows: yield-to-worst / price-to-worst for callables reduce to a
min over independent rows, so callables cost nothing structurally and the same
kernel serves every instrument type.

Bad inputs never abort the book: each request gets its own `error` field.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from bondpricer.errors import BondPricerError, ConvergenceError, PricingError
from bondpricer.instruments.fixed import TermSheet
from bondpricer.instruments.schedule import build_schedule
from bondpricer.market.curve import Curve
from bondpricer.pricing.kernel import Scenario, build_scenarios, evaluate, pad_rows
from bondpricer.pricing.solver import rtsafe_decreasing
from bondpricer.types import BoolArray, FloatArray

CHUNK_ROWS = 4096


@dataclass(frozen=True)
class Request:
    bond_id: str
    settlement: date
    clean_price: float | None = None  # per 100 outstanding
    yield_: float | None = None  # annual, decimal, bond-frequency compounding

    def __post_init__(self) -> None:
        if (self.clean_price is None) == (self.yield_ is None):
            raise ValueError("exactly one of clean_price or yield_ must be given")


@dataclass
class Result:
    bond_id: str
    settlement: date
    clean_price: float = float("nan")
    dirty_price: float = float("nan")
    accrued: float = float("nan")
    ytm: float = float("nan")
    ytw: float = float("nan")
    worst: str = ""
    price_to_worst: float = float("nan")
    mod_duration: float = float("nan")
    mac_duration: float = float("nan")
    convexity: float = float("nan")
    dv01: float = float("nan")
    price_yield_elasticity: float = float("nan")
    z_spread_bps: float = float("nan")
    error: str = ""


@dataclass
class _Row:
    req_idx: int
    scenario: Scenario
    mode_price: bool
    target_or_yield: float  # dirty target (price mode) or yield (yield mode)


def _solve_zspread(
    rows: list[_Row], dirty: FloatArray, curve: Curve, settlements: list[date]
) -> tuple[FloatArray, FloatArray]:
    """Z-spread (continuous, over the zero curve) matching each row's dirty price."""
    n = len(rows)
    m = max(len(r.scenario.cash) for r in rows)
    tau = np.zeros((n, m))
    disc = np.zeros((n, m))
    cash = np.zeros((n, m))
    for i, (r, s) in enumerate(zip(rows, settlements, strict=True)):
        k = len(r.scenario.cash)
        t_pay = np.asarray([(d - curve.valuation_date).days / 365.0 for d in r.scenario.pay_dates])
        t_set = (s - curve.valuation_date).days / 365.0
        df = curve.df(t_pay) / curve.df(np.asarray([t_set]))[0]
        tau[i, :k] = t_pay - t_set
        disc[i, :k] = df
        cash[i, :k] = r.scenario.cash

    def func(z: FloatArray) -> tuple[FloatArray, FloatArray]:
        p = np.zeros(n)
        d = np.zeros(n)
        for j in range(m):
            pv = cash[:, j] * disc[:, j] * np.exp(-z * tau[:, j])
            p += pv
            d -= pv * tau[:, j]
        return p - dirty, d

    # tau/pay times can be negative only for coupons paid before settlement, which are excluded.
    return rtsafe_decreasing(func, np.zeros(n), f_tol=1e-12 * np.maximum(1.0, dirty))


def _solve_chunk_yields(
    tgt: FloatArray, mode_price: BoolArray, expo: FloatArray, cash: FloatArray, freq: FloatArray
) -> tuple[FloatArray, BoolArray]:
    """Yields per row: solved from the dirty-price target in price mode, passed through otherwise."""
    y: FloatArray = tgt.copy()
    ok: BoolArray = np.ones(len(tgt), dtype=bool)
    if not mode_price.any():
        return y, ok

    def func(x: FloatArray) -> tuple[FloatArray, FloatArray]:
        kx = evaluate(x, expo, cash, freq)
        return kx.dirty - np.where(mode_price, tgt, 0.0), kx.d1

    solved, conv = rtsafe_decreasing(func, np.full(len(tgt), 0.05), f_tol=1e-12 * np.maximum(1.0, tgt))
    return np.where(mode_price, solved, tgt), np.where(mode_price, conv, True)


def price_book(
    termsheets: dict[str, TermSheet],
    requests: list[Request],
    curve: Curve | None = None,
) -> list[Result]:
    results = [Result(r.bond_id, r.settlement) for r in requests]
    rows: list[_Row] = []
    for i, req in enumerate(requests):
        try:
            ts = termsheets.get(req.bond_id)
            if ts is None:
                raise PricingError(f"unknown bond_id {req.bond_id}")
            if req.yield_ is not None and not np.isfinite(req.yield_):
                raise PricingError("yield must be finite")
            if req.clean_price is not None and not (np.isfinite(req.clean_price) and req.clean_price > 0):
                raise PricingError("clean price must be finite and positive")
            scenarios = build_scenarios(ts, build_schedule(ts), req.settlement)
        except BondPricerError as exc:
            results[i].error = str(exc)
            continue
        results[i].accrued = scenarios[0].accrued
        for sc in scenarios:
            if req.clean_price is not None:
                rows.append(_Row(i, sc, True, req.clean_price + sc.accrued))
            else:
                assert req.yield_ is not None
                rows.append(_Row(i, sc, False, req.yield_))

    # Sort by width so padding stays small; sort is stable and keyed deterministically.
    order = sorted(range(len(rows)), key=lambda k: (len(rows[k].scenario.cash), rows[k].req_idx, k))
    row_y = np.full(len(rows), np.nan)
    row_dirty = np.full(len(rows), np.nan)
    row_d1 = np.full(len(rows), np.nan)
    row_d2 = np.full(len(rows), np.nan)
    row_mac = np.full(len(rows), np.nan)
    row_ok = np.zeros(len(rows), dtype=bool)
    row_z = np.full(len(rows), np.nan)

    for c0 in range(0, len(order), CHUNK_ROWS):
        idx = order[c0 : c0 + CHUNK_ROWS]
        chunk = [rows[k] for k in idx]
        expo, cash, freq = pad_rows([r.scenario for r in chunk])
        mode_price = np.asarray([r.mode_price for r in chunk])
        tgt = np.asarray([r.target_or_yield for r in chunk])

        y, ok = _solve_chunk_yields(tgt, mode_price, expo, cash, freq)
        kr = evaluate(y, expo, cash, freq)
        pos = np.asarray(idx)
        row_y[pos], row_dirty[pos] = y, kr.dirty
        row_d1[pos], row_d2[pos], row_mac[pos], row_ok[pos] = kr.d1, kr.d2, kr.mac_num, ok

        if curve is not None:
            dirty_for_z = kr.dirty
            z, zok = _solve_zspread(chunk, dirty_for_z, curve, [results[r.req_idx].settlement for r in chunk])
            row_z[pos] = np.where(zok, z * 1e4, np.nan)

    by_req: dict[int, list[int]] = {}
    for k, r in enumerate(rows):
        by_req.setdefault(r.req_idx, []).append(k)

    for i, ks in by_req.items():
        res = results[i]
        req = requests[i]
        mat = ks[0]  # MATURITY scenario is always built first
        if not row_ok[mat]:
            res.error = str(
                ConvergenceError(
                    f"{req.bond_id}: price {req.clean_price} outside attainable range or no convergence"
                )
            )
            continue
        f = rows[mat].scenario.freq
        y, p = row_y[mat], row_dirty[mat]
        res.ytm = float(y)
        res.dirty_price = float(p)
        res.clean_price = float(p - res.accrued)
        res.mac_duration = float(row_mac[mat] / (f * p))
        res.mod_duration = float(res.mac_duration / (1.0 + y / f))
        res.convexity = float(row_d2[mat] / p)
        res.dv01 = float(-row_d1[mat] * 1e-4)
        res.price_yield_elasticity = float(row_d1[mat] * y / p)
        res.z_spread_bps = float(row_z[mat])

        scen_ok = [k for k in ks if row_ok[k]]
        if req.clean_price is not None:
            worst = min(scen_ok, key=lambda k: (row_y[k], k))
            res.ytw = float(row_y[worst])
            res.worst = rows[worst].scenario.label
            res.price_to_worst = float(req.clean_price)
        else:
            worst = min(scen_ok, key=lambda k: (row_dirty[k], k))
            assert req.yield_ is not None
            res.ytw = req.yield_
            res.worst = rows[worst].scenario.label
            res.price_to_worst = float(row_dirty[worst] - res.accrued)
    for res in results:
        if not res.error and np.isnan(res.dirty_price):
            res.error = "not priced"
    return results
