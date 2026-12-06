"""Reprice every committed TreasuryDirect note and bond auction (2018-2026).

Treasury publishes a high yield (3 decimals, percent) and a price per 100 (6 decimals) for each
auction.  Two independent checks per auction:
* yield from the published price must match the published yield to the price's resolution
  (6 decimals of price is about 1e-6 pct of yield), far tighter than the 3-decimal yield rounding;
* price from the published yield must match the published price within the price move implied by
  half a unit of the last yield digit (0.0005 pct) times the bond's own duration.

Settlement is the auction issue date and the schedule starts at the original dated date, which is
what makes reopenings (settling mid coupon period) a real test.  The data is committed, so no
network is used.  Discovered while building this: Treasury discounts the fractional first period
with simple interest, so COMPOUND stub discounting misses 25 of 726 reopenings by up to 1e-3 pct.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from bondpricer.engine import Request, price_book
from bondpricer.instruments.fixed import CouponStep, TermSheet

DATA = Path(__file__).resolve().parents[2] / "data" / "market"
YIELD_RESOLUTION_PCT = 5e-6  # published price is 6 dp; this is a generous bound on its yield effect
PUBLISHED_YIELD_HALF_ULP = 0.0005  # percent


def _d(s: str) -> date:
    return date.fromisoformat(s[:10])


def _auctions() -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for name in ("ust_notes", "ust_bonds"):
        out.extend(json.loads((DATA / f"{name}.json").read_text())["auctions"])
    return out


def _termsheet(a: dict[str, str], stub: str) -> TermSheet:
    start = _d(a["originalDatedDate"] or a["datedDate"])
    return TermSheet(
        bond_id=a["cusip"],
        issue_date=start,
        maturity_date=_d(a["maturityDate"]),
        coupons=(CouponStep(from_date=start, rate=float(a["interestRate"]) / 100.0),),
        frequency=2,
        day_count="ACT_ACT_ICMA",
        bdc="FOLLOWING",
        calendar="US_GOVT",
        eom=True,
        stub_compounding=stub,
    )


AUCTIONS = _auctions()


def test_snapshot_is_substantial() -> None:
    assert len(AUCTIONS) > 700
    assert sum(a["reopening"] == "Yes" for a in AUCTIONS) > 150


def test_yield_from_published_price_matches_published_yield() -> None:
    worst = 0.0
    for a in AUCTIONS:
        r = price_book(
            {"X": _termsheet(a, "SIMPLE")},
            [Request("X", _d(a["issueDate"]), clean_price=float(a["highPrice"]))],
        )[0]
        assert not r.error, (a["cusip"], r.error)
        diff = abs(r.ytm * 100.0 - float(a["highYield"]))
        worst = max(worst, diff)
        assert diff < YIELD_RESOLUTION_PCT, (a["cusip"], a["issueDate"], diff)
    assert worst < YIELD_RESOLUTION_PCT


def test_price_from_published_yield_within_rounding_of_published_price() -> None:
    for a in AUCTIONS:
        ts = _termsheet(a, "SIMPLE")
        r = price_book({"X": ts}, [Request("X", _d(a["issueDate"]), yield_=float(a["highYield"]) / 100.0)])[0]
        assert not r.error, (a["cusip"], r.error)
        bound = r.mod_duration * PUBLISHED_YIELD_HALF_ULP / 100.0 * r.dirty_price + 1e-6
        assert abs(r.clean_price - float(a["highPrice"])) <= bound, (a["cusip"], a["issueDate"])


def test_compound_stub_misses_reopenings_which_documents_the_treasury_convention() -> None:
    """Negative control: the street convention is measurably wrong against Treasury inside a period."""
    misses = 0
    for a in AUCTIONS:
        r = price_book(
            {"X": _termsheet(a, "COMPOUND")},
            [Request("X", _d(a["issueDate"]), clean_price=float(a["highPrice"]))],
        )[0]
        misses += abs(r.ytm * 100.0 - float(a["highYield"])) > YIELD_RESOLUTION_PCT
    assert misses >= 20


@pytest.mark.parametrize(
    "a", AUCTIONS[:: max(1, len(AUCTIONS) // 12)], ids=lambda a: f"{a['cusip']}-{a['issueDate'][:10]}"
)
def test_dirty_price_identity_on_sampled_auctions(a: dict[str, str]) -> None:
    r = price_book(
        {"X": _termsheet(a, "SIMPLE")}, [Request("X", _d(a["issueDate"]), clean_price=float(a["highPrice"]))]
    )[0]
    assert r.dirty_price == pytest.approx(r.clean_price + r.accrued, abs=1e-12)
