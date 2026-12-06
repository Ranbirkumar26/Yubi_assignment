from datetime import date

import pytest

from bondpricer.instruments.fixed import CouponStep, TermSheet


def make_ts(**kw) -> TermSheet:
    base = dict(
        bond_id="T",
        issue_date=date(2020, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupons=(CouponStep(from_date=date(2020, 1, 15), rate=0.06),),
        frequency=2,
    )
    base.update(kw)
    return TermSheet(**base)


@pytest.fixture
def ts():
    return make_ts()
