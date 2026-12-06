"""CPI history and the TIPS reference-CPI rule.

Reference CPI on day D of month M is CPI(M-3) + (D-1)/days(M) * (CPI(M-2) - CPI(M-3)): a three
month lag with straight-line daily interpolation, so the index ratio moves every day while the
underlying print is monthly.  Missing prints (October 2025, lapse in appropriations) are stored
as None and raise on use rather than being bridged silently; the official fallback formula is a
policy choice that belongs to the caller.
"""

from __future__ import annotations

import calendar
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from bondpricer.errors import MarketDataError

LAG_MONTHS = 3


def _shift(year: int, month: int, k: int) -> tuple[int, int]:
    idx = year * 12 + (month - 1) + k
    return idx // 12, idx % 12 + 1


@dataclass(frozen=True)
class CpiHistory:
    monthly: Mapping[tuple[int, int], float | None]

    @staticmethod
    def from_json(path: Path) -> CpiHistory:
        raw = json.loads(path.read_text())["monthly"]
        return CpiHistory({(int(k[:4]), int(k[5:7])): v for k, v in raw.items()})

    def index(self, year: int, month: int) -> float:
        v = self.monthly.get((year, month))
        if v is None:
            raise MarketDataError(f"CPI for {year}-{month:02d} is not available")
        return v

    def reference_cpi(self, d: date) -> float:
        y0, m0 = _shift(d.year, d.month, -LAG_MONTHS)
        y1, m1 = _shift(d.year, d.month, -LAG_MONTHS + 1)
        c0, c1 = self.index(y0, m0), self.index(y1, m1)
        days = calendar.monthrange(d.year, d.month)[1]
        return c0 + (d.day - 1) / days * (c1 - c0)

    def index_ratio(self, d: date, base_cpi: float) -> float:
        return self.reference_cpi(d) / base_cpi
