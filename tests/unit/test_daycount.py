from datetime import date

import pytest

from bondpricer.conventions.daycount import (
    DayCount,
    act_act_icma,
    thirty_360_us,
    thirty_e_360,
    thirty_e_360_isda,
    year_fraction,
)
from bondpricer.errors import PricingError


def test_act_act_isda_published_example():
    # ISDA 2006 definitions example: 61/365 + 121/366
    assert year_fraction(DayCount.ACT_ACT_ISDA, date(2003, 11, 1), date(2004, 5, 1)) == pytest.approx(
        0.497724, abs=1e-6
    )


def test_act_basis_simple():
    assert year_fraction(DayCount.ACT_360, date(2024, 1, 1), date(2024, 7, 1)) == 182 / 360
    assert year_fraction(DayCount.ACT_365F, date(2024, 1, 1), date(2025, 1, 1)) == 366 / 365


def test_30_360_us_february_rules():
    # d1 is the last day of Feb -> treated as 30, so a 31st end date also becomes 30
    assert thirty_360_us(date(2023, 2, 28), date(2023, 8, 31)) == 180 / 360
    # both ends are last-day-of-Feb (2024 is leap): exactly one 360-day year
    assert thirty_360_us(date(2023, 2, 28), date(2024, 2, 29)) == 1.0
    # d1 = 31 -> 30, then d2 = 31 -> 30
    assert thirty_360_us(date(2024, 1, 31), date(2024, 3, 31)) == 60 / 360
    # d1 = 15 keeps d2 = 31
    assert thirty_360_us(date(2024, 1, 15), date(2024, 3, 31)) == 76 / 360


def test_30e_variants_differ_on_feb_maturity():
    d1, d2 = date(2023, 8, 31), date(2024, 2, 29)
    assert thirty_e_360(d1, d2) == pytest.approx(179 / 360)
    assert thirty_e_360_isda(d1, d2, maturity=d2) == pytest.approx(179 / 360)
    assert thirty_e_360_isda(d1, d2, maturity=date(2030, 1, 1)) == pytest.approx(180 / 360)


def test_icma_regular_period_is_exactly_one_over_freq():
    grid = [date(2024, 1, 31), date(2024, 7, 31), date(2025, 1, 31)]
    assert act_act_icma(grid[0], grid[1], grid, 2) == 0.5
    assert act_act_icma(grid[1], grid[2], grid, 2) == 0.5


def test_icma_additive_across_split():
    grid = [date(2024, 1, 15), date(2024, 7, 15)]
    a, m, b = grid[0], date(2024, 3, 1), grid[1]
    assert act_act_icma(a, m, grid, 2) + act_act_icma(m, b, grid, 2) == pytest.approx(0.5, abs=1e-15)


def test_icma_requires_grid_and_rejects_reverse():
    with pytest.raises(PricingError):
        year_fraction(DayCount.ACT_ACT_ICMA, date(2024, 1, 1), date(2024, 2, 1))
    with pytest.raises(PricingError):
        year_fraction(DayCount.ACT_360, date(2024, 2, 1), date(2024, 1, 1))


def test_zero_length_interval():
    for dc in DayCount:
        grid = [date(2024, 1, 1), date(2024, 7, 1)]
        assert year_fraction(dc, date(2024, 3, 1), date(2024, 3, 1), grid=grid, freq=2) == 0.0
