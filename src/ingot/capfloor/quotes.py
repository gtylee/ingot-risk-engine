"""Normal term-volatility quote specification and selection."""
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
        if self.stripping_discount_reference is not None:
            ref=self.stripping_discount_reference
            parts=ref.split("/") if isinstance(ref,str) else []
            if len(parts)!=3 or parts[:2]!=["Yield",quote_ccy] or not parts[-1] or parts[-1]!=parts[-1].strip():
                raise UnsupportedInputError("invalid cap/floor stripping DiscountCurve reference or currency")
        if type(self.include_atm) is not bool or self.include_atm:
            raise UnsupportedInputError("ATM cap/floor quotes are outside the absolute-strike closure")
        if self.input_type.strip().lower() not in {"termvolatilities", "term volatilities"}:
            raise UnsupportedInputError("only configured cap/floor term volatilities are supported")
        if self.volatility_type.strip().lower() != "normal":
            raise UnsupportedInputError("only normal cap/floor volatility is supported")
        if self.interpolate_on.strip().lower() not in {"optionletvolatilities", "optionlet", "termvolatilities"}:
            raise UnsupportedInputError("unsupported cap/floor volatility interpolation input")
        if type(self.at_par_coupons) is not bool:
            raise ValueError("cap/floor curve coupon mode must be bool")
        if self.settlement_days != 0:
            raise UnsupportedInputError("only zero-settlement-day cap/floor stripping is supported")


def decode_normal_capfloor_quote(quote_id: str, *, currency: str, index: str,
                                 rate_period: str) -> tuple[str,float] | None:
    """Decode selected normal vol coordinates without changing their meaning.

    ORE's market datum parser accepts a term and index tenor, optionally an
    explicit index name, then ATM flag, relative-strike flag and strike. This
    bounded surface accepts only absolute strikes (`0/0`) with no cap/floor
    direction suffix. A compact synthetic key is not an ORE term-vol quote.
    Other currency/tenor families are unselected; malformed or different-index
    quotes in the selected family must never masquerade as valid strikes.
    """
    if not isinstance(quote_id,str):
        raise UnsupportedInputError("cap/floor quote identity must be a string")
    parts=quote_id.strip().upper().split("/")
    if parts[:3] != ["CAPFLOOR","RATE_NVOL",currency.upper()]:
        return None
    if len(parts) not in {8,9} or parts[-1] in {"C","F"}:
        raise UnsupportedInputError(f"unsupported cap/floor quote layout {quote_id!r}")
    offset=int(len(parts)==9)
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


def _quote_rows(snapshot: object, spec: CapFloorCalibrationSpec) -> tuple[list[str], dict[str, dict[float, tuple[float, str]]]]:
    values: Mapping[str, float] = getattr(snapshot, "quote_values")
    rows: dict[str, dict[float, tuple[float, str]]] = {}
    for quote_id, value in values.items():
        coordinate=decode_normal_capfloor_quote(quote_id,currency=spec.quote_currency,
                                               index=spec.index,rate_period=spec.rate_period)
        if coordinate is None:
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
        raise UnsupportedInputError(f"no selected normal cap/floor quotes for {spec.index}/{spec.rate_period}")
    def tenor_years(text: str) -> float:
        p = _period(text)
        scale = {ql.Days: 1/365.0, ql.Weeks: 7/365.0, ql.Months: 1/12.0, ql.Years: 1.0}.get(p.units())
        if scale is None:
            raise UnsupportedInputError(f"unsupported cap/floor expiry unit in {text!r}")
        return p.length() * scale
    expiries = sorted(rows, key=tenor_years)
    return expiries, rows
