"""In-memory instrument and curve store.

No database on purpose: the service is a pricing layer over a static book, state is small and
reproducible from `data/`, and an in-memory dict keeps `docker run` self-contained.  Curves are
content-addressed (sha256 of the canonical quote set), so re-posting the same quotes is
idempotent and ids are stable across restarts.  A Postgres-backed implementation can replace
this class without touching routes (deferred, see CLAUDE.md).
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import date
from pathlib import Path

from bondpricer.datagen import CURVE_PAR, CURVE_TENORS, VALUATION_DATE
from bondpricer.instruments.fixed import TermSheet
from bondpricer.instruments.frn import FrnTermSheet
from bondpricer.instruments.inflation import IlbTermSheet
from bondpricer.instruments.union import parse_instrument
from bondpricer.market.cpi import CpiHistory
from bondpricer.market.curve import Curve
from bondpricer.market.interpolation import InterpKind

Instrument = TermSheet | FrnTermSheet | IlbTermSheet
DEFAULT_CURVE_ID = "default"


def curve_key(valuation: date, tenors: list[float], par: list[float], kind: InterpKind) -> str:
    payload = json.dumps([valuation.isoformat(), tenors, par, kind.value], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class Repository:
    def __init__(self, data_dir: Path) -> None:
        self._lock = threading.Lock()
        self.instruments: dict[str, Instrument] = {}
        self.curves: dict[str, Curve] = {}
        self.curve_quotes: dict[str, tuple[list[float], list[float]]] = {}
        sheets = data_dir / "sample" / "termsheets.json"
        if sheets.exists():
            for raw in json.loads(sheets.read_text()):
                ts = parse_instrument(raw)
                self.instruments[ts.bond_id] = ts
        cpi = data_dir / "market" / "cpi_u.json"
        self.cpi: CpiHistory | None = CpiHistory.from_json(cpi) if cpi.exists() else None
        self.put_curve(
            VALUATION_DATE, list(CURVE_TENORS), list(CURVE_PAR), InterpKind.LOG_LINEAR_DF, DEFAULT_CURVE_ID
        )

    def put_instrument(self, ts: Instrument) -> None:
        with self._lock:
            self.instruments[ts.bond_id] = ts

    def put_curve(
        self,
        valuation: date,
        tenors: list[float],
        par: list[float],
        kind: InterpKind,
        curve_id: str | None = None,
    ) -> str:
        cid = curve_id or curve_key(valuation, tenors, par, kind)
        curve = Curve.from_par_quotes(valuation, tenors, par, kind)
        with self._lock:
            self.curves[cid] = curve
            self.curve_quotes[cid] = (tenors, par)
        return cid
