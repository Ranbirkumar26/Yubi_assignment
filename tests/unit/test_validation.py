from datetime import date

import pytest
from pydantic import ValidationError

from bondpricer.engine import Request, price_book
from bondpricer.instruments.fixed import AmortStep, CallStep, CouponStep
from conftest import make_ts


def test_rejects_non_finite_and_out_of_range():
    for bad in (float("nan"), float("inf"), -0.01, 1.5):
        with pytest.raises(ValidationError):
            CouponStep(from_date=date(2020, 1, 1), rate=bad)


def test_rejects_bad_structure():
    with pytest.raises(ValidationError):
        make_ts(maturity_date=date(2019, 1, 1))
    with pytest.raises(ValidationError):
        make_ts(frequency=3)
    with pytest.raises(ValidationError):
        make_ts(coupons=(CouponStep(from_date=date(2021, 1, 1), rate=0.05),))  # starts after issue
    with pytest.raises(ValidationError):
        make_ts(maturity_date=date(2150, 1, 15))
    with pytest.raises(ValidationError):
        make_ts(extra_field=1)


def test_rejects_bad_amortization():
    a = AmortStep(date=date(2025, 1, 15), fraction=0.5)
    b = AmortStep(date=date(2026, 1, 15), fraction=0.5)
    with pytest.raises(ValidationError):
        make_ts(amortization=(a, b))  # sums to 1: nothing left for maturity
    with pytest.raises(ValidationError):
        make_ts(amortization=(b, a))  # unsorted
    with pytest.raises(ValidationError):
        make_ts(amortization=(a, a))  # duplicate


def test_rejects_bad_calls():
    with pytest.raises(ValidationError):
        make_ts(calls=(CallStep(date=date(2031, 1, 15), price=100),))
    with pytest.raises(ValidationError):
        make_ts(calls=(CallStep(date=date(2025, 1, 15), price=float("nan")),))


def test_batch_isolates_bad_requests():
    ts = make_ts()
    res = price_book(
        {"T": ts},
        [
            Request("T", date(2030, 1, 15), clean_price=100.0),  # settlement on maturity
            Request("T", date(2019, 1, 1), clean_price=100.0),  # before issue
            Request("NOPE", date(2024, 1, 1), clean_price=100.0),  # unknown bond
            Request("T", date(2024, 1, 1), clean_price=float("nan")),
            Request("T", date(2024, 1, 1), clean_price=1e-9),  # unattainable price
            Request("T", date(2024, 1, 1), clean_price=100.0),  # fine
        ],
    )
    assert [bool(r.error) for r in res] == [True, True, True, True, True, False]


def test_request_needs_exactly_one_input():
    with pytest.raises(ValueError):
        Request("T", date(2024, 1, 1))
    with pytest.raises(ValueError):
        Request("T", date(2024, 1, 1), clean_price=100.0, yield_=0.05)
