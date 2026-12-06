"""Request and response models.  Instruments reuse the engine's own pydantic term sheets, so the
API accepts exactly the documents the CLI does (discriminated on `instrument_type`)."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bondpricer.market.interpolation import InterpKind


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class InstrumentRef(_Strict):
    """Either a registered `bond_id` or an inline term sheet document."""

    bond_id: str | None = None
    instrument: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _one_of(self) -> InstrumentRef:
        if (self.bond_id is None) == (self.instrument is None):
            raise ValueError("give exactly one of bond_id or instrument")
        return self


class PriceRequest(InstrumentRef):
    settlement: date
    clean_price: float | None = None
    yield_: float | None = Field(default=None, alias="yield")
    curve_id: str | None = None
    # FRN inputs
    index_rate: float | None = None
    normal_vol: float = 0.0
    fixings: dict[date, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _price_or_yield(self) -> PriceRequest:
        if self.clean_price is not None and self.yield_ is not None:
            raise ValueError("give at most one of clean_price or yield")
        return self


class BatchItem(_Strict):
    bond_id: str
    settlement: date
    clean_price: float | None = None
    yield_: float | None = Field(default=None, alias="yield")

    @model_validator(mode="after")
    def _exactly_one(self) -> BatchItem:
        if (self.clean_price is None) == (self.yield_ is None):
            raise ValueError("exactly one of clean_price or yield")
        return self


class BatchRequest(_Strict):
    items: list[BatchItem] = Field(min_length=1, max_length=100_000)
    curve_id: str | None = None


class CurveRequest(_Strict):
    valuation_date: date
    tenors: list[float] = Field(min_length=1)
    par_rates: list[float] = Field(min_length=1)
    interpolation: InterpKind = InterpKind.LOG_LINEAR_DF


class KrdRequest(InstrumentRef):
    settlement: date
    z_spread: float = 0.0
    curve_id: str | None = None


class OasRequest(InstrumentRef):
    settlement: date
    clean_price: float
    mean_reversion: float = Field(default=0.03, ge=0.0)
    sigma: float = Field(default=0.01, gt=0.0)
    steps_per_year: int = Field(default=48, ge=4, le=400)
    curve_id: str | None = None


class RfqColumns(_Strict):
    bond: list[int]
    client: list[int]
    tier: list[int]
    markup: list[float]
    size: list[float]
    filled: list[int]


class ElasticityRequest(_Strict):
    rfq: RfqColumns | None = None
    panel_seed: int | None = None
    n_rfq: int = Field(default=20000, ge=1000, le=200_000)
    n_boot: int = Field(default=100, ge=20, le=1000)

    @model_validator(mode="after")
    def _one_source(self) -> ElasticityRequest:
        if (self.rfq is None) == (self.panel_seed is None):
            raise ValueError("give exactly one of rfq or panel_seed")
        return self
