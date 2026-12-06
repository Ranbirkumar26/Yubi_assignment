"""Contract tests for the HTTP service."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from bondpricer.service import create_app

DATA = Path(__file__).resolve().parents[2] / "data"

CALLABLE = {
    "bond_id": "CALL1",
    "issue_date": "2026-01-15",
    "maturity_date": "2031-01-15",
    "coupons": [{"from_date": "2026-01-15", "rate": 0.07}],
    "frequency": 2,
    "day_count": "THIRTY_360_US",
    "bdc": "UNADJUSTED",
    "calendar": "WEEKEND",
    "eom": False,
    "calls": [{"date": "2029-01-15", "price": 100.0}, {"date": "2030-01-15", "price": 100.0}],
}


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app(DATA))


def test_health_and_bond_listing(client: TestClient) -> None:
    h = client.get("/healthz").json()
    assert h["status"] == "ok" and h["backend"] in {"rust", "numpy"} and h["bonds"] > 0
    page = client.get("/v1/bonds", params={"limit": 5}).json()
    assert len(page["items"]) == 5 and page["total"] >= 5
    bid = page["items"][0]["bond_id"]
    assert client.get(f"/v1/bonds/{bid}").json()["bond_id"] == bid
    assert client.get("/v1/bonds/NOPE").status_code == 404


def test_price_yield_round_trip_over_http(client: TestClient) -> None:
    bid = client.get("/v1/bonds", params={"limit": 1}).json()["items"][0]["bond_id"]
    mat = client.get(f"/v1/bonds/{bid}").json()
    settle = mat["issue_date"]
    from_yield = client.post("/v1/price", json={"bond_id": bid, "settlement": settle, "yield": 0.06}).json()
    back = client.post(
        "/v1/price", json={"bond_id": bid, "settlement": settle, "clean_price": from_yield["clean_price"]}
    ).json()
    assert back["ytm"] == pytest.approx(0.06, abs=1e-9)
    assert from_yield["instrument_type"] == "FIXED"


def test_validation_errors_are_422_with_message(client: TestClient) -> None:
    r = client.post("/v1/price", json={"bond_id": "NOPE", "settlement": "2026-01-15", "yield": 0.05})
    assert r.status_code == 404
    r = client.post("/v1/price", json={"settlement": "2026-01-15", "yield": 0.05})
    assert r.status_code == 422
    r = client.post("/v1/price", json={"instrument": {"bond_id": "x"}, "settlement": "2026-01-15"})
    assert r.status_code == 422


def test_cashflows_endpoint_matches_engine(client: TestClient) -> None:
    client.put("/v1/bonds", json=CALLABLE)
    body = client.get("/v1/bonds/CALL1/cashflows", params={"settlement": "2026-01-15"}).json()
    labels = [s["scenario"] for s in body["scenarios"]]
    assert labels[0] == "MATURITY" and len(labels) == 3
    flows = body["scenarios"][0]["flows"]
    assert flows[-1]["amount"] == pytest.approx(103.5)  # last coupon 3.5 plus par
    assert len(flows) == 10


def test_frn_at_reset_with_zero_spread_is_par(client: TestClient) -> None:
    doc = {
        "instrument_type": "FRN",
        "bond_id": "F1",
        "issue_date": "2026-01-15",
        "maturity_date": "2029-01-15",
        "frequency": 4,
        "bdc": "UNADJUSTED",
        "calendar": "WEEKEND",
        "eom": False,
    }
    r = client.post("/v1/price", json={"instrument": doc, "settlement": "2026-01-15"}).json()
    assert r["model_clean"] == pytest.approx(100.0, abs=1e-8)
    m = client.post(
        "/v1/price", json={"instrument": doc, "settlement": "2026-01-15", "clean_price": 99.5}
    ).json()
    assert (
        m["margin_shift_bps"] < 0.0 < m["curve_discount_margin_bps"]
    )  # below par: investors want more spread
    assert m["curve_discount_margin_bps"] == pytest.approx(-m["margin_shift_bps"])


def test_ilb_real_yield_to_invoice_price(client: TestClient) -> None:
    doc = {
        "instrument_type": "ILB",
        "bond_id": "T1",
        "issue_date": "2025-07-15",
        "maturity_date": "2030-07-15",
        "real_coupon": 0.0125,
    }
    r = client.post("/v1/price", json={"instrument": doc, "settlement": "2025-08-15", "yield": 0.012}).json()
    assert r["index_ratio"] > 0.99 and r["nominal_dirty"] == pytest.approx(r["real_dirty"] * r["index_ratio"])
    back = client.post(
        "/v1/price", json={"instrument": doc, "settlement": "2025-08-15", "clean_price": r["real_clean"]}
    ).json()
    assert back["real_yield"] == pytest.approx(0.012, abs=1e-9)


def test_missing_cpi_month_is_an_error_not_a_fallback(client: TestClient) -> None:
    doc = {
        "instrument_type": "ILB",
        "bond_id": "T2",
        "issue_date": "2025-07-15",
        "maturity_date": "2030-07-15",
        "real_coupon": 0.0125,
    }
    # reference CPI for 2026-01-15 needs October 2025 (3 month lag), which BLS never published
    r = client.post("/v1/price", json={"instrument": doc, "settlement": "2026-01-15", "yield": 0.012})
    assert r.status_code == 422 and "MarketDataError" in r.json()["error"]


def test_batch_matches_single_calls_and_reports_row_errors(client: TestClient) -> None:
    ids = [i["bond_id"] for i in client.get("/v1/bonds", params={"limit": 20}).json()["items"]]
    items = []
    for b in ids:
        d = client.get(f"/v1/bonds/{b}").json()["issue_date"]
        items.append({"bond_id": b, "settlement": d, "yield": 0.055})
    batch = client.post("/v1/price/batch", json={"items": items}).json()
    assert batch["count"] == len(items)
    for it, res in zip(items, batch["results"], strict=True):
        single = client.post("/v1/price", json=it).json()
        assert res["clean_price"] == single["clean_price"]  # bitwise: same engine, same backend
    assert (
        client.post("/v1/price/batch", json={"items": [{**items[0], "bond_id": "NOPE"}]}).status_code == 404
    )


def test_curve_bootstrap_is_idempotent_and_reprices_par(client: TestClient) -> None:
    body = {
        "valuation_date": "2026-01-15",
        "tenors": [0.25, 1, 2, 5],
        "par_rates": [0.04, 0.042, 0.044, 0.047],
        "interpolation": "MONOTONE_CONVEX",
    }
    a = client.post("/v1/curves/bootstrap", json=body).json()
    b = client.post("/v1/curves/bootstrap", json=body).json()
    assert a["curve_id"] == b["curve_id"]
    got = client.get(f"/v1/curves/{a['curve_id']}").json()
    assert got["interpolation"] == "MONOTONE_CONVEX" and all(p["df"] < 1 for p in got["points"])
    assert client.get("/v1/curves/missing").status_code == 404


def test_key_rate_durations_partition_effective_duration(client: TestClient) -> None:
    client.put("/v1/bonds", json=CALLABLE)
    r = client.post("/v1/risk/krd", json={"bond_id": "CALL1", "settlement": "2026-01-15"}).json()
    assert r["krd_sum"] == pytest.approx(r["effective_duration"], rel=1e-6)
    assert all(v >= -1e-9 for v in r["krd"])


def test_oas_endpoint_round_trip(client: TestClient) -> None:
    client.put("/v1/bonds", json=CALLABLE)
    r = client.post(
        "/v1/oas",
        json={"bond_id": "CALL1", "settlement": "2026-01-15", "clean_price": 101.0, "steps_per_year": 24},
    ).json()
    assert r["clean"] == pytest.approx(101.0, abs=1e-6)
    assert r["option_value"] < 0.0  # the issuer owns the call
    assert r["effective_duration"] > 0.0


def test_elasticity_endpoint_recovers_truth(client: TestClient) -> None:
    r = client.post("/v1/elasticity/fit", json={"panel_seed": 3, "n_rfq": 10000, "n_boot": 20}).json()
    lo, hi = r["ci95"]
    assert lo < r["true_elasticity"] < hi
    assert abs(r["pooled_ols"] - r["true_elasticity"]) > 3 * abs(r["elasticity"] - r["true_elasticity"])
    assert client.post("/v1/elasticity/fit", json={}).status_code == 422


def test_concurrent_requests_equal_sequential(client: TestClient) -> None:
    ids = [i["bond_id"] for i in client.get("/v1/bonds", params={"limit": 40}).json()["items"]]
    reqs = []
    for b in ids:
        d = client.get(f"/v1/bonds/{b}").json()["issue_date"]
        reqs.append({"bond_id": b, "settlement": d, "yield": 0.05})
    seq = [client.post("/v1/price", json=q).json() for q in reqs]
    with ThreadPoolExecutor(max_workers=16) as pool:
        par = list(pool.map(lambda q: client.post("/v1/price", json=q).json(), reqs * 3))
    assert par == seq * 3


def test_metrics_exposition(client: TestClient) -> None:
    client.get("/healthz")
    text = client.get("/metrics").text
    assert 'bondpricer_requests_total{method="GET",route="/healthz",status="200"}' in text
    assert (
        "bondpricer_request_seconds_bucket" in text and "bondpricer_inflight_requests 1" in text
    )  # the scrape itself
