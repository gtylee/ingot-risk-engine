"""Normal term-volatility quote specification and selection."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from typing import Mapping
import QuantLib as ql
from ingot.adapters.ore_input import UnsupportedInputError
from .conventions import _period


@dataclass(frozen=True, slots=True)
class CapFloorCalibrationSpec:
    index: str
    curve_id: str
    rate_period: str
    calendar: str
    business_day_convention: str
    day_counter: str
    settlement_days: int = 0
    input_type: str = "TermVolatilities"
    volatility_type: str = "Normal"
    interpolate_on: str = "OptionletVolatilities"
    include_atm: bool = False
    quote_currency: str | None = None

    def __post_init__(self) -> None:
        for name in ("index", "curve_id", "rate_period", "calendar", "business_day_convention", "day_counter"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
            object.__setattr__(self, name, value.strip())
        if self.settlement_days < 0:
            raise ValueError("settlement_days must be non-negative")
        quote_ccy = (self.quote_currency or self.curve_id[:3]).strip().upper()
        if len(quote_ccy) != 3 or not quote_ccy.isalpha():
            raise ValueError("quote_currency must be a three-letter currency code")
        object.__setattr__(self, "quote_currency", quote_ccy)
        if self.input_type.strip().lower() not in {"termvolatilities", "term volatilities"}:
            raise UnsupportedInputError("only configured cap/floor term volatilities are supported")
        if self.volatility_type.strip().lower() != "normal":
            raise UnsupportedInputError("only normal cap/floor volatility is supported")
        if self.interpolate_on.strip().lower() not in {"optionletvolatilities", "optionlet"}:
            raise UnsupportedInputError("cap/floor volatilities must interpolate on optionlet volatilities")


def _quote_rows(snapshot: object, spec: CapFloorCalibrationSpec) -> tuple[list[str], dict[str, dict[float, tuple[float, str]]]]:
    values: Mapping[str, float] = getattr(snapshot, "quote_values")
    prefix = f"CAPFLOOR/RATE_NVOL/{spec.quote_currency}/"
    rows: dict[str, dict[float, tuple[float, str]]] = {}
    for quote_id, value in values.items():
        key = quote_id.strip().upper()
        if not key.startswith(prefix):
            continue
        parts = key.split("/")
        if len(parts) not in {6, 8, 9}:
            continue
        expiry = parts[3]
        period = parts[4]
        if period != spec.rate_period.upper():
            continue
        if len(parts) == 6:
            strike_txt = parts[5]
        else:
            # ORE standard surface quotes use two zero tags before strike;
            # tagged ATM quotes encode ATM as final field 1.
            is_atm = len(parts) == 9 and parts[-3] == "1" and parts[-2] == "0" and parts[-1] == "1"
            strike_txt = "0" if is_atm else parts[-1]
        try:
            strike = float(strike_txt)
            vol = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid cap/floor quote {quote_id!r}") from exc
        if not isfinite(strike) or not isfinite(vol) or vol < 0:
            raise ValueError(f"invalid cap/floor quote value for {quote_id!r}")
        row = rows.setdefault(expiry, {})
        if strike in row:
            raise ValueError(f"duplicate cap/floor strike {strike:g} for expiry {expiry}")
        row[strike] = (vol, quote_id)
    if not rows:
        raise UnsupportedInputError(f"no selected normal cap/floor quotes for {spec.index}/{spec.rate_period}")
    def tenor_years(text: str) -> float:
        p = _period(text)
        scale = {ql.Days: 1/365.0, ql.Weeks: 7/365.0, ql.Months: 1/12.0, ql.Years: 1.0}.get(p.units())
        if scale is None:
            raise UnsupportedInputError(f"unsupported cap/floor expiry unit in {text!r}")
        return p.length() * scale
    expiries = sorted(rows, key=tenor_years)
    return expiries, rows
