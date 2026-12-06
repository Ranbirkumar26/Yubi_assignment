"""Hand-checkable and published worked examples, independent of any library.

* ISDA 2006 definitions, ACT/ACT example: 1 Nov 2003 to 1 May 2004 = 61/365 + 121/366.
* 30/360 US, 30E/360 and ACT/360 spot checks with the day counts written out.
* Textbook price: 5-year 6% semiannual bond at an 8% yield is 91.889 (annuity plus redemption),
  recomputed here in closed form rather than copied.
* Boundary identities that any correct convention satisfies.
"""

from __future__ import annotations

from datetime import date

import pytest

from bondpricer.conventions.daycount import act_act_isda, thirty_360_us, thirty_e_360
from bondpricer.engine import Request, price_book
from conftest import make_ts


def test_isda_act_act_example() -> None:
    assert act_act_isda(date(2003, 11, 1), date(2004, 5, 1)) == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)
    assert act_act_isda(date(2003, 11, 1), date(2004, 5, 1)) == pytest.approx(0.497724, abs=5e-7)


def test_thirty_360_spot_checks() -> None:
    assert thirty_360_us(date(2020, 1, 31), date(2020, 3, 31)) == 60 / 360  # 31 -> 30 both ends
    assert thirty_360_us(date(2020, 2, 29), date(2021, 2, 28)) == 360 / 360  # both end of Feb
    # d1 < 30 and d2 = 31: US keeps 31 (76 days), European always rolls 31 to 30 (75 days)
    assert thirty_360_us(date(2020, 1, 15), date(2020, 3, 31)) == 76 / 360
    assert thirty_e_360(date(2020, 1, 15), date(2020, 3, 31)) == 75 / 360


def test_textbook_five_year_semiannual_price() -> None:
    n, c, y = 10, 3.0, 0.04
    expected = c * (1 - (1 + y) ** -n) / y + 100 * (1 + y) ** -n
    ts = make_ts(maturity_date=date(2025, 1, 15), issue_date=date(2020, 1, 15))
    r = price_book({"T": ts}, [Request("T", date(2020, 1, 15), yield_=0.08)])[0]
    assert r.clean_price == pytest.approx(expected, abs=1e-10)
    assert r.clean_price == pytest.approx(91.889, abs=5e-4)
    assert r.accrued == 0.0


@pytest.mark.parametrize("coupon", [0.01, 0.045, 0.1])
def test_par_bond_prices_at_par_on_coupon_dates(coupon: float) -> None:
    ts = make_ts(coupons=(make_ts().coupons[0].model_copy(update={"rate": coupon}),))
    for settle in (date(2020, 1, 15), date(2023, 7, 15)):
        r = price_book({"T": ts}, [Request("T", settle, yield_=coupon)])[0]
        assert r.clean_price == pytest.approx(100.0, abs=1e-10)


def test_zero_coupon_closed_form() -> None:
    ts = make_ts(coupons=(make_ts().coupons[0].model_copy(update={"rate": 0.0}),))
    r = price_book({"T": ts}, [Request("T", date(2020, 1, 15), yield_=0.05)])[0]
    assert r.clean_price == pytest.approx(100.0 / 1.025**20, abs=1e-10)
    assert r.mac_duration == pytest.approx(10.0, abs=1e-10)  # a zero's Macaulay duration is its maturity
