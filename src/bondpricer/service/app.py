"""FastAPI application factory.

Handlers are plain `def`, so Starlette runs them in its thread pool; the NumPy and Rust kernels
release the GIL for the heavy part, which is what lets batch requests overlap.  Domain errors
(`BondPricerError`, `MarketDataError`, bad documents) become 422 with the engine's message;
unknown ids are 404.  Non-finite floats are mapped to null because JSON has no NaN.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, is_dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import ValidationError

from bondpricer.analytics.panel import fit_fixed_effects, pooled_slope
from bondpricer.analytics.quoting import holdout_report, recommend_markup
from bondpricer.datagen import RfqPanel, generate_rfq_panel
from bondpricer.engine import Request as PriceReq
from bondpricer.engine import price_book
from bondpricer.errors import BondPricerError
from bondpricer.instruments.fixed import TermSheet
from bondpricer.instruments.frn import FrnTermSheet
from bondpricer.instruments.inflation import IlbTermSheet
from bondpricer.instruments.schedule import build_schedule
from bondpricer.instruments.union import parse_instrument
from bondpricer.market.curve import Curve
from bondpricer.pricing import backend
from bondpricer.pricing.callable import effective_measures, solve_oas, value_with_options
from bondpricer.pricing.frn import flat_index_margin, required_margin, value_frn
from bondpricer.pricing.inflation import quote_from_real_yield, real_yield_from_real_price
from bondpricer.pricing.kernel import build_scenarios
from bondpricer.risk.sensitivities import key_rate_durations
from bondpricer.service.metrics import Metrics
from bondpricer.service.repository import DEFAULT_CURVE_ID, Instrument, Repository
from bondpricer.service.schemas import (
    BatchRequest,
    CurveRequest,
    ElasticityRequest,
    InstrumentRef,
    KrdRequest,
    OasRequest,
    PriceRequest,
)
from bondpricer.types import Row

STATIC_DIR_ENV = "BONDPRICER_STATIC"


def _jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses, arrays, dates and non-finite floats to JSON-safe values."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return _jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.floating | float):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, date):
        return obj.isoformat()
    return obj


def clean(obj: Any) -> dict[str, Any]:
    """Top-level payloads are always objects."""
    out: dict[str, Any] = _jsonable(obj)
    return out


def create_app(data_dir: Path | None = None) -> FastAPI:
    repo = Repository(data_dir or Path(os.environ.get("BONDPRICER_DATA", "data")))
    metrics = Metrics()
    app = FastAPI(title="bondpricer", version="2.0.0")

    @app.middleware("http")
    async def instrument(request: Request, call_next: Any) -> Response:
        metrics.start()
        t0 = time.perf_counter()
        status = 500
        try:
            response: Response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            template = getattr(route, "path", "unmatched")
            metrics.observe(request.method, template, status, time.perf_counter() - t0)

    @app.exception_handler(BondPricerError)
    async def domain_error(_: Request, exc: BondPricerError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"error": type(exc).__name__, "detail": str(exc)})

    @app.exception_handler(ValueError)
    async def value_error(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"error": "ValueError", "detail": str(exc)})

    def resolve(ref: InstrumentRef) -> Instrument:
        if ref.bond_id is not None:
            ts = repo.instruments.get(ref.bond_id)
            if ts is None:
                raise HTTPException(404, f"unknown bond_id {ref.bond_id}")
            return ts
        assert ref.instrument is not None
        try:
            return parse_instrument(ref.instrument)
        except ValidationError as exc:
            raise ValueError(str(exc)) from exc

    def curve_of(curve_id: str | None) -> Curve:
        cid = curve_id or DEFAULT_CURVE_ID
        curve = repo.curves.get(cid)
        if curve is None:
            raise HTTPException(404, f"unknown curve_id {cid}")
        return curve

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "backend": backend.active(), "bonds": len(repo.instruments)}

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus() -> str:
        return metrics.render()

    @app.get("/v1/bonds")
    def list_bonds(instrument_type: str | None = None, limit: int = 200, offset: int = 0) -> dict[str, Any]:
        items = [
            {"bond_id": b, "instrument_type": ts.instrument_type, "maturity_date": ts.maturity_date}
            for b, ts in sorted(repo.instruments.items())
            if instrument_type is None or ts.instrument_type == instrument_type
        ]
        return clean({"total": len(items), "items": items[offset : offset + limit]})

    @app.get("/v1/bonds/{bond_id}")
    def get_bond(bond_id: str) -> Any:
        ts = repo.instruments.get(bond_id)
        if ts is None:
            raise HTTPException(404, f"unknown bond_id {bond_id}")
        return JSONResponse(content=clean(ts.model_dump(mode="json")))

    @app.put("/v1/bonds")
    def put_bond(doc: dict[str, Any]) -> dict[str, Any]:
        try:
            ts = parse_instrument(doc)
        except ValidationError as exc:
            raise ValueError(str(exc)) from exc
        repo.put_instrument(ts)
        return {"bond_id": ts.bond_id, "instrument_type": ts.instrument_type}

    @app.get("/v1/bonds/{bond_id}/cashflows")
    def cashflows(bond_id: str, settlement: date) -> dict[str, Any]:
        ts = repo.instruments.get(bond_id)
        if ts is None:
            raise HTTPException(404, f"unknown bond_id {bond_id}")
        if not isinstance(ts, TermSheet):
            raise ValueError(
                "cash flows are deterministic only for fixed-rate bonds; price FRN/ILB via /v1/price"
            )
        sc = build_scenarios(ts, build_schedule(ts), settlement)
        out = []
        for s in sc:
            out.append(
                {
                    "scenario": s.label,
                    "accrued": s.accrued,
                    "flows": [{"date": d, "amount": c} for d, c in zip(s.pay_dates, s.cash, strict=True)],
                }
            )
        return clean({"bond_id": bond_id, "settlement": settlement, "scenarios": out})

    @app.post("/v1/price")
    def price(req: PriceRequest) -> dict[str, Any]:
        ts = resolve(req)
        if isinstance(ts, TermSheet):
            if (req.clean_price is None) == (req.yield_ is None):
                raise ValueError("fixed-rate pricing needs exactly one of clean_price or yield")
            res = price_book(
                {ts.bond_id: ts},
                [PriceReq(ts.bond_id, req.settlement, clean_price=req.clean_price, yield_=req.yield_)],
                curve_of(req.curve_id),
            )[0]
            if res.error:
                raise ValueError(res.error)
            return clean({"instrument_type": "FIXED", **asdict(res)})
        if isinstance(ts, FrnTermSheet):
            curve = curve_of(req.curve_id)
            val = value_frn(ts, req.settlement, curve, None, req.fixings, req.normal_vol)
            body: dict[str, Any] = {
                "instrument_type": "FRN",
                "model_dirty": val.dirty,
                "model_clean": val.clean,
                "accrued": val.accrued,
                "flows": [{"date": d, "amount": c} for d, c in zip(val.pay_dates, val.cash, strict=True)],
            }
            if req.clean_price is not None:
                # The solver shifts the coupon margin until value equals the quote, so a below-par
                # quote gives a negative shift; the investor's discount margin is the mirror image.
                shift = required_margin(
                    ts, req.settlement, req.clean_price, curve, None, req.fixings, req.normal_vol
                )
                body["margin_shift_bps"] = 1e4 * shift
                body["curve_discount_margin_bps"] = 1e4 * (ts.spread - shift)
                if req.index_rate is not None:
                    body["discount_margin_bps"] = 1e4 * flat_index_margin(
                        ts, req.settlement, req.clean_price, req.index_rate
                    )
            return clean(body)
        if isinstance(ts, IlbTermSheet):
            if repo.cpi is None:
                raise HTTPException(503, "CPI history not loaded")
            if (req.clean_price is None) == (req.yield_ is None):
                raise ValueError("ILB pricing needs exactly one of clean_price (real) or yield (real)")
            quote = (
                quote_from_real_yield(ts, req.settlement, req.yield_, repo.cpi)
                if req.yield_ is not None
                else real_yield_from_real_price(ts, req.settlement, float(req.clean_price or 0.0), repo.cpi)
            )
            return clean({"instrument_type": "ILB", **asdict(quote)})
        raise HTTPException(500, "unhandled instrument type")

    @app.post("/v1/price/batch")
    def price_batch(req: BatchRequest) -> dict[str, Any]:
        missing = sorted({i.bond_id for i in req.items if i.bond_id not in repo.instruments})
        if missing:
            raise HTTPException(404, f"unknown bond_id(s): {', '.join(missing[:5])}")
        fixed = {b: ts for b, ts in repo.instruments.items() if isinstance(ts, TermSheet)}
        non_fixed = sorted({i.bond_id for i in req.items if i.bond_id not in fixed})
        if non_fixed:
            raise ValueError(f"batch pricing supports fixed-rate bonds only: {', '.join(non_fixed[:5])}")
        results = price_book(
            fixed,
            [PriceReq(i.bond_id, i.settlement, i.clean_price, i.yield_) for i in req.items],
            curve_of(req.curve_id),
        )
        return clean(
            {"count": len(results), "backend": backend.active(), "results": [asdict(r) for r in results]}
        )

    @app.post("/v1/curves/bootstrap")
    def bootstrap_curve(req: CurveRequest) -> dict[str, Any]:
        cid = repo.put_curve(req.valuation_date, req.tenors, req.par_rates, req.interpolation)
        return curve_body(cid)

    def curve_body(cid: str) -> dict[str, Any]:
        curve = curve_of(cid)
        tenors = repo.curve_quotes[cid][0]
        grid = np.unique(np.concatenate([np.asarray(tenors), np.linspace(0.25, max(tenors), 40)]))
        df = curve.df(grid)
        return clean(
            {
                "curve_id": cid,
                "valuation_date": curve.valuation_date,
                "interpolation": curve.kind.value,
                "quotes": {"tenors": tenors, "par_rates": repo.curve_quotes[cid][1]},
                "points": [
                    {
                        "t": t,
                        "df": d,
                        "zero": -math.log(d) / t,
                        "forward": float(curve.forward(np.array([t]))[0]),
                    }
                    for t, d in zip(grid, df, strict=True)
                ],
            }
        )

    @app.get("/v1/curves/{curve_id}")
    def get_curve(curve_id: str) -> dict[str, Any]:
        return curve_body(curve_id)

    @app.post("/v1/risk/krd")
    def krd(req: KrdRequest) -> dict[str, Any]:
        ts = resolve(req)
        if not isinstance(ts, TermSheet):
            raise ValueError("key-rate durations are implemented for fixed-rate bonds")
        sc = build_scenarios(ts, build_schedule(ts), req.settlement)[0]
        out = key_rate_durations(sc.cash, sc.pay_dates, req.settlement, curve_of(req.curve_id), req.z_spread)
        return clean(
            {
                "bond_id": ts.bond_id,
                "key_tenors": out.tenors,
                "krd": out.krd,
                "krd_sum": float(np.sum(out.krd)),
                "effective_duration": out.effective_duration,
                "effective_convexity": out.effective_convexity,
                "dirty_price": out.dirty_price,
            }
        )

    @app.post("/v1/oas")
    def oas(req: OasRequest) -> dict[str, Any]:
        ts = resolve(req)
        if not isinstance(ts, TermSheet):
            raise ValueError("OAS applies to fixed-rate bonds with call or put schedules")
        curve = curve_of(req.curve_id)
        s = solve_oas(
            ts, req.settlement, req.clean_price, curve, req.mean_reversion, req.sigma, req.steps_per_year
        )
        val = value_with_options(
            ts, req.settlement, curve, req.mean_reversion, req.sigma, s, req.steps_per_year
        )
        eff = effective_measures(
            ts, req.settlement, curve, req.mean_reversion, req.sigma, s, steps_per_year=req.steps_per_year
        )
        return clean(
            {
                "bond_id": ts.bond_id,
                "oas_bps": 1e4 * s,
                "clean": val.clean,
                "straight_dirty": val.straight_dirty,
                "option_value": val.option_value,
                "effective_duration": eff.duration,
                "effective_convexity": eff.convexity,
                "dv01": eff.dv01,
            }
        )

    @app.post("/v1/elasticity/fit")
    def elasticity(req: ElasticityRequest) -> dict[str, Any]:
        if req.panel_seed is not None:
            panel = generate_rfq_panel(req.panel_seed, n_rfq=req.n_rfq)
        else:
            assert req.rfq is not None
            r = req.rfq
            if not (
                len(r.bond) == len(r.client) == len(r.tier) == len(r.markup) == len(r.size) == len(r.filled)
            ):
                raise ValueError("rfq columns must have equal length")
            panel = RfqPanel(
                np.asarray(r.bond, dtype=np.int64),
                np.asarray(r.client, dtype=np.int64),
                np.asarray(r.tier, dtype=np.int64),
                np.asarray(r.markup, dtype=np.float64),
                np.asarray(r.size, dtype=np.float64),
                np.asarray(r.filled, dtype=np.int64),
                float("nan"),
                float("nan"),
            )
        x = np.log1p(panel.markup)
        controls = np.column_stack([panel.tier == 1, panel.tier == 2]).astype(float)
        fe = fit_fixed_effects(x, panel.size, panel.bond, panel.client, controls)
        hold = holdout_report(panel, seed=0)
        rec = recommend_markup(panel, size=5e6, tier=0, n_boot=req.n_boot, seed=0)
        body: Row = {
            "n": fe.n,
            "elasticity": fe.elasticity,
            "ci95": fe.ci95,
            "clusters": fe.n_clusters,
            "pooled_ols": pooled_slope(x, panel.size),
            "holdout": {"log_loss": hold.log_loss_model, "log_loss_base": hold.log_loss_base_rate},
            "calibration": hold.calibration,
            "quote": {"markup_bp": rec.markup_bp, "ci95_bp": rec.ci95_bp, "reason": rec.reason},
            "true_elasticity": panel.true_elasticity,
        }
        return clean(body)

    static = os.environ.get(STATIC_DIR_ENV)
    if static and Path(static).is_dir():
        from fastapi.staticfiles import StaticFiles

        app.mount("/", StaticFiles(directory=static, html=True), name="dashboard")
    return app
