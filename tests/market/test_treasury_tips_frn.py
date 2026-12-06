"""Reprice committed TIPS and FRN auction results.

TIPS: real clean price from the published real yield must equal the published unadjusted price,
the index ratio must equal published ratio (5 dp), and price x ratio the published adjusted price.
Auctions that need the missing October 2025 CPI print are skipped and counted.

FRN: the flat-index discount margin must match the published one.  Exact for auctions settling on
a coupon boundary; for reopenings inside a period the accrued uses the then-current coupon whose
fixing is not in the snapshot, so a wider but still tight bound applies.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from bondpricer.errors import MarketDataError
from bondpricer.instruments.frn import FrnTermSheet
from bondpricer.instruments.inflation import IlbTermSheet
from bondpricer.instruments.schedule import build_schedule
from bondpricer.market.cpi import CpiHistory
from bondpricer.pricing.frn import flat_index_margin
from bondpricer.pricing.inflation import quote_from_real_yield

DATA = Path(__file__).resolve().parents[2] / "data" / "market"
CPI = CpiHistory.from_json(DATA / "cpi_u.json")


def _d(s: str) -> date:
    return date.fromisoformat(s[:10])


def _load(name: str) -> list[dict[str, str]]:
    return json.loads((DATA / name).read_text())["auctions"]


def test_tips_auctions_match_published_prices_and_ratios() -> None:
    priced = skipped = 0
    for a in _load("ust_tips.json"):
        if not a["unadjustedPrice"]:
            continue
        start = _d(a["originalDatedDate"] or a["datedDate"])
        ts = IlbTermSheet(
            bond_id="I",
            issue_date=start,
            maturity_date=_d(a["maturityDate"]),
            real_coupon=float(a["interestRate"]) / 100.0,
            base_cpi=float(a["referenceCpiOnOriginalDatedDate"]),
        )
        try:
            q = quote_from_real_yield(ts, _d(a["issueDate"]), float(a["highYield"]) / 100.0, CPI)
        except MarketDataError:
            skipped += 1
            continue
        priced += 1
        assert q.real_clean == pytest.approx(float(a["unadjustedPrice"]), abs=2e-6), a["cusip"]
        assert q.index_ratio == pytest.approx(float(a["indexRatioOnIssueDate"]), abs=1e-5), a["cusip"]
        # published ratio is rounded to 5 dp, so the adjusted price carries up to ~0.5e-5 x price of rounding
        assert q.nominal_clean == pytest.approx(float(a["highPrice"]), abs=1e-3), a["cusip"]
    assert priced >= 100
    assert skipped <= 3


def test_published_base_cpi_agrees_with_the_cpi_history_rule() -> None:
    checked = 0
    for a in _load("ust_tips.json"):
        if not a["referenceCpiOnOriginalDatedDate"]:
            continue
        start = _d(a["originalDatedDate"] or a["datedDate"])
        try:
            ref = CPI.reference_cpi(start)
        except MarketDataError:
            continue
        assert ref == pytest.approx(float(a["referenceCpiOnOriginalDatedDate"]), abs=5e-5), a["cusip"]
        checked += 1
    assert checked >= 100


def test_frn_flat_index_margin_matches_published() -> None:
    boundary = reopen = 0
    for a in _load("ust_frn.json"):
        if not (a["highDiscountMargin"] and a["highPrice"] and a["indexDeterminationRate"]):
            continue
        start = _d(a["originalDatedDate"] or a["datedDate"])
        ts = FrnTermSheet(
            bond_id="F",
            issue_date=start,
            maturity_date=_d(a["maturityDate"]),
            spread=float(a["spread"]) / 100.0,
            frequency=4,
            day_count="ACT_ACT_ICMA",
            calendar="US_GOVT",
            bdc="FOLLOWING",
        )
        issue = _d(a["issueDate"])
        dm = (
            flat_index_margin(ts, issue, float(a["highPrice"]), float(a["indexDeterminationRate"]) / 100.0)
            * 100.0
        )
        period = next(p for p in build_schedule(ts.schedule_sheet()).periods if p.end > issue)
        err = abs(dm - float(a["highDiscountMargin"]))
        if issue == period.start:
            boundary += 1
            assert err < 5e-5, (a["cusip"], a["issueDate"], err)
        else:
            reopen += 1
            assert err < 2e-3, (a["cusip"], a["issueDate"], err)
    assert boundary >= 20 and reopen >= 30
