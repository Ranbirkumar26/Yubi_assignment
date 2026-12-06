"""Rust kernel against the NumPy reference, plus determinism contracts.

Skipped when the extension is not installed (the NumPy backend is then the only backend).
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import fields
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from conftest import make_ts

pytest.importorskip("bondpricer_core")

from bondpricer.datagen import generate  # noqa: E402
from bondpricer.engine import Request, price_book  # noqa: E402
from bondpricer.instruments.fixed import CallStep, CouponStep  # noqa: E402
from bondpricer.market.curve import Curve  # noqa: E402
from bondpricer.pricing.callable import value_with_options  # noqa: E402

REL = 1e-12


@pytest.fixture(scope="module")
def book():
    ds = generate(11, 400, 5)
    terms = {t.bond_id: t for t in ds.termsheets}
    reqs = [
        Request(
            q["bond_id"], date.fromisoformat(q["settlement_date"]), clean_price=float(q["mid_clean_price"])
        )
        for q in ds.quotes
    ]
    yreqs = [Request(r.bond_id, r.settlement, yield_=0.043) for r in reqs[:100]]
    return terms, reqs + yreqs


def _run(monkeypatch: pytest.MonkeyPatch, backend: str, terms, reqs):
    monkeypatch.setenv("BONDPRICER_BACKEND", backend)
    return price_book(terms, reqs)


def test_engine_results_agree_across_backends(monkeypatch: pytest.MonkeyPatch, book) -> None:
    terms, reqs = book
    a = _run(monkeypatch, "numpy", terms, reqs)
    b = _run(monkeypatch, "rust", terms, reqs)
    assert len(a) == len(b) > 400
    for ra, rb in zip(a, b, strict=True):
        assert ra.error == rb.error
        for f in fields(ra):
            va, vb = getattr(ra, f.name), getattr(rb, f.name)
            if isinstance(va, float) and not np.isnan(va):
                assert vb == pytest.approx(va, rel=REL, abs=1e-12), (ra.bond_id, f.name)


def test_treasury_style_simple_stub_agrees(monkeypatch: pytest.MonkeyPatch) -> None:
    ts = make_ts(stub_compounding="SIMPLE")
    reqs = [Request("T", date(2024, 9, 28), clean_price=p) for p in (80.0, 100.0, 120.0)]
    a = _run(monkeypatch, "numpy", {"T": ts}, reqs)
    b = _run(monkeypatch, "rust", {"T": ts}, reqs)
    for ra, rb in zip(a, b, strict=True):
        assert rb.ytm == pytest.approx(ra.ytm, rel=REL)
        assert rb.convexity == pytest.approx(ra.convexity, rel=REL)


def test_unattainable_price_fails_the_same_way(monkeypatch: pytest.MonkeyPatch) -> None:
    ts = make_ts()
    reqs = [
        Request("T", date(2024, 9, 28), clean_price=1e-9),
        Request("T", date(2024, 9, 28), clean_price=1e9),
    ]
    a = _run(monkeypatch, "numpy", {"T": ts}, reqs)
    b = _run(monkeypatch, "rust", {"T": ts}, reqs)
    assert [bool(r.error) for r in a] == [bool(r.error) for r in b] == [True, True]


def test_rust_result_bitwise_independent_of_batch_composition(monkeypatch: pytest.MonkeyPatch, book) -> None:
    terms, reqs = book
    monkeypatch.setenv("BONDPRICER_BACKEND", "rust")
    full = price_book(terms, reqs)
    rng = np.random.default_rng(0)
    for k in rng.integers(0, len(reqs), 25):
        alone = price_book(terms, [reqs[int(k)]])[0]
        assert alone.ytm == full[int(k)].ytm
        assert alone.dirty_price == full[int(k)].dirty_price
        assert alone.convexity == full[int(k)].convexity
    shuffled = list(reversed(reqs))
    again = price_book(terms, shuffled)
    assert [r.ytm for r in reversed(again)] == [r.ytm for r in full]


def test_rust_result_bitwise_independent_of_thread_count() -> None:
    code = (
        "import hashlib, struct\n"
        "from datetime import date\n"
        "from bondpricer.datagen import generate\n"
        "from bondpricer.engine import Request, price_book\n"
        "ds = generate(5, 300, 3)\n"
        "terms = {t.bond_id: t for t in ds.termsheets}\n"
        "reqs = [Request(q['bond_id'], date.fromisoformat(q['settlement_date']),\n"
        "                clean_price=float(q['mid_clean_price'])) for q in ds.quotes]\n"
        "res = price_book(terms, reqs)\n"
        "h = hashlib.sha256()\n"
        "for r in res: h.update(struct.pack('<ddd', r.ytm, r.dirty_price, r.convexity))\n"
        "print(h.hexdigest())\n"
    )
    root = Path(__file__).resolve().parents[2]
    digests = set()
    for threads in ("1", "3", "8"):
        env = {
            **os.environ,
            "RAYON_NUM_THREADS": threads,
            "BONDPRICER_BACKEND": "rust",
            "PYTHONPATH": str(root / "src"),
        }
        out = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        digests.add(out.stdout.strip())
    assert len(digests) == 1


@pytest.mark.parametrize("sigma", [0.004, 0.015])
def test_hull_white_value_agrees_across_backends(monkeypatch: pytest.MonkeyPatch, sigma: float) -> None:
    today = date(2024, 1, 15)
    t = np.array([0.0, 1.0, 5.0, 12.0])
    curve = Curve(today, t, -np.array([0.0, 0.035, 0.2, 0.62]))
    dates = [date(2026, 1, 15), date(2027, 1, 15)]
    ts = make_ts(
        issue_date=today,
        maturity_date=date(2029, 1, 15),
        coupons=(CouponStep(from_date=today, rate=0.06),),
        calendar="WEEKEND",
        bdc="UNADJUSTED",
        eom=False,
        calls=tuple(CallStep(date=d, price=100.0) for d in dates),
    )
    monkeypatch.setenv("BONDPRICER_BACKEND", "numpy")
    a = value_with_options(ts, today, curve, 0.04, sigma)
    monkeypatch.setenv("BONDPRICER_BACKEND", "rust")
    b = value_with_options(ts, today, curve, 0.04, sigma)
    assert b.dirty == pytest.approx(a.dirty, rel=REL)
    assert b.straight_dirty == pytest.approx(a.straight_dirty, rel=REL)


def test_invalid_backend_name_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from bondpricer.errors import PricingError
    from bondpricer.pricing import backend

    monkeypatch.setenv("BONDPRICER_BACKEND", "gpu")
    with pytest.raises(PricingError):
        backend.active()
