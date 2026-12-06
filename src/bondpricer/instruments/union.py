"""One entry point to parse any instrument from JSON, discriminated on `instrument_type`.

Documents without the field are fixed-rate bonds, so every v1 file still loads unchanged.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field, TypeAdapter

from bondpricer.instruments.fixed import TermSheet
from bondpricer.instruments.frn import FrnTermSheet
from bondpricer.instruments.inflation import IlbTermSheet

Instrument = Annotated[TermSheet | FrnTermSheet | IlbTermSheet, Field(discriminator="instrument_type")]
_ADAPTER: TypeAdapter[Instrument] = TypeAdapter(Instrument)


def parse_instrument(raw: dict[str, Any]) -> TermSheet | FrnTermSheet | IlbTermSheet:
    data = dict(raw)
    data.setdefault("instrument_type", "FIXED")
    return _ADAPTER.validate_python(data)


__all__ = ["Instrument", "parse_instrument"]
