"""Snapshot US Treasury auction results from the public TreasuryDirect API.

Run manually (needs network); the committed JSON snapshot is what the tests read, so
tests never touch the network.  Only fields the validation needs are kept, and
auctions without a published high yield and price are dropped.

    python scripts/fetch_treasury.py --type Note --start 2018-01-01 --end 2026-11-30 \\
        --out data/market/ust_notes.json
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://www.treasurydirect.gov/TA_WS/securities/search"
KEEP = [
    "cusip",
    "type",
    "securityType",
    "securityTerm",
    "issueDate",
    "datedDate",
    "originalDatedDate",
    "originalIssueDate",
    "maturityDate",
    "interestRate",
    "highYield",
    "highPrice",
    "pricePerAmount",
    "frequencyOfInterestPayments",
    "firstInterestPaymentLength",
    "reopening",
    "floatingRate",
    "indexRatioOnIssueDate",
    "referenceCpiOnIssueDate",
    "referenceCpiOnOriginalDatedDate",
    "unadjustedPrice",
    "unadjustedAccruedInterest",
    "adjustedAccruedInterest",
    "indexDeterminationRate",
    "indexDeterminationDate",
    "spread",
    "highDiscountMargin",
    "adjustedPrice",
    "standardInterestPayment",
]


def fetch_window(sec_type: str, start: str, end: str) -> list[dict[str, str]]:
    q = urllib.parse.urlencode({"format": "json", "type": sec_type, "startDate": start, "endDate": end})
    with urllib.request.urlopen(f"{API}?{q}", timeout=60) as resp:  # noqa: S310 (fixed https host)
        rows = json.load(resp)
    return [{k: r.get(k, "") for k in KEEP} for r in rows if r.get("highPrice") or r.get("adjustedPrice")]


def fetch(sec_type: str, start: str, end: str) -> list[dict[str, str]]:
    """The endpoint truncates long windows, so query one calendar year at a time."""
    out: dict[str, dict[str, str]] = {}
    for year in range(int(start[:4]), int(end[:4]) + 1):
        lo, hi = max(start, f"{year}-01-01"), min(end, f"{year}-12-31")
        for row in fetch_window(sec_type, lo, hi):
            out[row["cusip"] + row["issueDate"]] = row
    return sorted(out.values(), key=lambda r: (r["issueDate"], r["cusip"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True, choices=["Note", "Bond", "TIPS", "FRN"])
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = fetch(a.type, a.start, a.end)
    payload = {"source": API, "type": a.type, "start": a.start, "end": a.end, "auctions": rows}
    a.out.write_text(json.dumps(payload, indent=1))
    print(f"wrote {len(rows)} {a.type} auctions to {a.out}")


if __name__ == "__main__":
    main()
