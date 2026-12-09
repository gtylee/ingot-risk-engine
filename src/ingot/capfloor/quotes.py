"""Typed term/optionlet source-volatility quote specification and selection."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from typing import Mapping
import QuantLib as ql
from ingot.errors import UnsupportedInputError
from ingot.conventions.indices import resolve_index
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
    stripping_discount_reference: str | None = None
    at_par_coupons: bool = True
    output_volatility_type: str = "Normal"
    time_interpolation: str = "LinearFlat"
    strike_interpolation: str = "LinearFlat"
    allow_extrapolation: bool = False
    quote_includes_index_name: bool = False
    projection_reference: str | None = None

    def __post_init__(self) -> None:
        for name in ("index", "curve_id", "rate_period", "calendar", "business_day_convention", "day_counter"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
            object.__setattr__(self, name, value.strip())
        if self.settlement_days < 0:
            raise ValueError("settlement_days must be non-negative")
        try:
            index = resolve_index(self.index, tenor=self.rate_period)
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid cap/floor quote index/tenor: {exc}") from exc
        quote_ccy = (self.quote_currency or index.currency).strip().upper()
        if quote_ccy != index.currency or index.overnight:
            raise UnsupportedInputError("cap/floor quote currency and term index must agree")
        object.__setattr__(self, "quote_currency", quote_ccy)
        for reference in (self.stripping_discount_reference,self.projection_reference):
            if reference is None:
                continue
            ref=reference
            parts=ref.split("/") if isinstance(ref,str) else []
            if len(parts)!=3 or parts[:2]!=["Yield",quote_ccy] or not parts[-1] or parts[-1]!=parts[-1].strip():
                raise UnsupportedInputError("invalid cap/floor projection or stripping DiscountCurve reference or currency")
        if type(self.include_atm) is not bool or self.include_atm:
            raise UnsupportedInputError("ATM cap/floor quotes are outside the absolute-strike closure")
        if self.input_type not in {"TermVolatilities", "OptionletVolatilities"}:
            raise UnsupportedInputError("unsupported cap/floor InputType")
        if self.volatility_type not in {"Normal", "Lognormal", "ShiftedLognormal"}:
            raise UnsupportedInputError("unsupported cap/floor VolatilityType")
        if self.output_volatility_type != "Normal":
            raise UnsupportedInputError("only normal cap/floor OutputVolatilityType is supported")
        if self.interpolate_on not in {"OptionletVolatilities", "TermVolatilities"}:
            raise UnsupportedInputError("unsupported cap/floor volatility interpolation input")
        if self.volatility_type != "Normal" and (self.input_type != "TermVolatilities" or
                self.interpolate_on != "OptionletVolatilities"):
            raise UnsupportedInputError("non-normal quotes require term input and linear optionlet stripping into normal")
        if self.time_interpolation not in {"Linear", "LinearFlat"} or self.strike_interpolation not in {"Linear", "LinearFlat"}:
            raise UnsupportedInputError("only linear cap/floor optionlet time/strike interpolation is supported")
        if type(self.allow_extrapolation) is not bool or type(self.quote_includes_index_name) is not bool:
            raise ValueError("cap/floor extrapolation and indexed quote selection must be bool")
        if type(self.at_par_coupons) is not bool:
            raise ValueError("cap/floor curve coupon mode must be bool")
        if self.settlement_days != 0:
            raise UnsupportedInputError("only zero-settlement-day cap/floor stripping is supported")


_QUOTE_TYPES = {"Normal": "RATE_NVOL", "Lognormal": "RATE_LNVOL", "ShiftedLognormal": "RATE_SLNVOL"}


def decode_capfloor_quote(quote_id: str, *, currency: str, index: str, rate_period: str,
                          volatility_type: str = "Normal", quote_includes_index_name: bool = False):
    """Decode the active quote type and explicit index/tenor/strike coordinates."""
    if not isinstance(quote_id,str):
        raise UnsupportedInputError("cap/floor quote identity must be a string")
    parts=quote_id.strip().upper().split("/")
    if parts[:3] == ["CAPFLOOR", "SHIFT", currency.upper()] and volatility_type == "ShiftedLognormal":
        # ORE requests this exact configured key, not an arbitrary pair default.
        expected = ["CAPFLOOR", "SHIFT", currency.upper()]
        if quote_includes_index_name:
            expected.append(index.upper())
        return ("SHIFT", 0.0) if parts == expected + [rate_period.upper()] else None
    if parts[:3] != ["CAPFLOOR", _QUOTE_TYPES[volatility_type], currency.upper()]:
        return None
    if len(parts) not in {8,9} or parts[-1] in {"C","F"}:
        raise UnsupportedInputError(f"unsupported cap/floor quote layout {quote_id!r}")
    offset=int(len(parts)==9)
    if quote_includes_index_name and (not offset or parts[3] != index.upper()):
        return None
    expiry,period=parts[3+offset:5+offset]
    if period!=rate_period.upper():
        return None
    if offset and parts[3]!=index.upper():
        raise UnsupportedInputError(f"cap/floor quote index {parts[3]!r} differs from selected {index!r}")
    if parts[5+offset:7+offset]!=["0","0"]:
        raise UnsupportedInputError(f"cap/floor quote must use explicit absolute 0/0 flags: {quote_id!r}")
    try:
        _period(expiry)
        strike=float(parts[7+offset])
    except (ValueError,RuntimeError) as exc:
        raise UnsupportedInputError(f"invalid cap/floor quote coordinate {quote_id!r}") from exc
    if not isfinite(strike):
        raise UnsupportedInputError(f"nonfinite selected cap/floor quote strike {quote_id!r}")
    return expiry,strike


def decode_normal_capfloor_quote(quote_id: str, *, currency: str, index: str,
                                 rate_period: str) -> tuple[str, float] | None:
    """Decode the absolute normal quote family used by existing exposure/risk adapters."""
    return decode_capfloor_quote(quote_id, currency=currency, index=index, rate_period=rate_period)


def source_shift_quote(snapshot, spec):
    if spec.volatility_type != "ShiftedLognormal":
        return 0.0, None
    keys = [key for key in snapshot.quote_values if decode_capfloor_quote(key,
        currency=spec.quote_currency, index=spec.index, rate_period=spec.rate_period,
        volatility_type=spec.volatility_type, quote_includes_index_name=spec.quote_includes_index_name)==("SHIFT",0.)]
    if len(keys) != 1:
        raise UnsupportedInputError("missing unique selected cap/floor shift quote")
    shift = float(snapshot.quote_values[keys[0]])
    if not isfinite(shift) or shift < 0:
        raise UnsupportedInputError("cap/floor shift must be finite and nonnegative")
    return shift, keys[0]


def _quote_rows(snapshot: object, spec: CapFloorCalibrationSpec) -> tuple[list[str], dict[str, dict[float, tuple[float, str]]]]:
    values: Mapping[str, float] = getattr(snapshot, "quote_values")
    rows: dict[str, dict[float, tuple[float, str]]] = {}
    for quote_id, value in values.items():
        coordinate=decode_capfloor_quote(quote_id,currency=spec.quote_currency,
            index=spec.index,rate_period=spec.rate_period,volatility_type=spec.volatility_type,
            quote_includes_index_name=spec.quote_includes_index_name)
        if coordinate is None or coordinate == ("SHIFT", 0.):
            continue
        expiry,strike=coordinate
        try:
            vol=float(value)
        except (TypeError,ValueError) as exc:
            raise ValueError(f"invalid cap/floor quote {quote_id!r}") from exc
        if not isfinite(vol) or vol < 0:
            raise ValueError(f"invalid cap/floor quote value for {quote_id!r}")
        row=rows.setdefault(expiry,{})
        if strike in row:
            raise ValueError(f"duplicate cap/floor strike {strike:g} for expiry {expiry}")
        row[strike]=(vol,quote_id)
    if not rows:
        raise UnsupportedInputError(f"no selected cap/floor quotes for {spec.index}/{spec.rate_period}")
    def tenor_years(text: str) -> float:
        p = _period(text)
        scale = {ql.Days: 1/365.0, ql.Weeks: 7/365.0, ql.Months: 1/12.0, ql.Years: 1.0}.get(p.units())
        if scale is None:
            raise UnsupportedInputError(f"unsupported cap/floor expiry unit in {text!r}")
        return p.length() * scale
    expiries = sorted(rows, key=tenor_years)
    return expiries, rows
