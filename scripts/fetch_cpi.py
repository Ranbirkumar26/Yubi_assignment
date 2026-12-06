"""Snapshot CPI-U (all items, NSA, 1982-84=100) from the free BLS public API v1.

v1 allows 10 years per request and needs no key.  Missing months (the October 2025 lapse in
appropriations) are stored as null so the loader can refuse to interpolate across them silently.

    python scripts/fetch_cpi.py --out data/market/cpi_u.json
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

API = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
SERIES = "CUUR0000SA0"


def fetch(start: int, end: int) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for lo in range(start, end + 1, 10):
        body = json.dumps({"seriesid": [SERIES], "startyear": str(lo), "endyear": str(min(lo + 9, end))})
        req = urllib.request.Request(API, data=body.encode(), headers={"Content-type": "application/json"})  # noqa: S310
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 (fixed https host)
            data = json.load(resp)
        for row in data["Results"]["series"][0]["data"]:
            if row["period"].startswith("M") and row["period"] != "M13":
                key = f"{row['year']}-{row['period'][1:]}"
                out[key] = float(row["value"]) if row["value"] not in ("-", "") else None
    return dict(sorted(out.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2006)
    ap.add_argument("--end", type=int, default=2026)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    series = fetch(a.start, a.end)
    a.out.write_text(json.dumps({"source": API, "series": SERIES, "monthly": series}, indent=1))
    print(f"wrote {len(series)} months to {a.out}")


if __name__ == "__main__":
    main()
