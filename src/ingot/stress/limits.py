"""Typed stress movements and explicit family-specific factor selectors."""
from __future__ import annotations

from dataclasses import dataclass, fields
from math import exp, isfinite
from numbers import Real
import re
from typing import ClassVar, Literal

from ingot.risk_factors import RiskFactorDefinition, RiskFactorKey


CoordinateUnit = Literal["basis_points", "percent", "log_percent"]
Family = Literal["rates", "credit", "equity", "fx", "volatility"]
_TENOR = re.compile(r"[1-9][0-9]*[DWMY]\Z")
_RATES = {"ZERO_RATE", "CURVE_QUOTE", "DISCOUNT_CURVE", "INDEX_CURVE", "YIELD_CURVE"}
_CREDIT = {"CREDIT_SPREAD", "CDS_SPREAD", "HAZARD_RATE"}
_VOLATILITY = {"OPTIONLET_VOLATILITY", "CAPFLOOR_VOLATILITY", "SWAPTION_VOLATILITY",
               "FX_VOLATILITY", "EQUITY_VOLATILITY", "VOLATILITY"}
_DECIMAL_RATE_UNITS = {"decimal", "decimal_rate", "decimal_spread", "decimal_hazard_rate"}
_DECIMAL_VOL_UNITS = {"decimal", "decimal_volatility", "decimal_rate_per_sqrt_year",
                      "decimal_volatility_per_sqrt_year"}


def finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a real finite number")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def text(value: object, label: str) -> str:
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a nonempty unpadded string")
    return value


def currency(value: str) -> str:
    result = text(value, "currency").upper()
    if len(result) != 3 or not result.isascii() or not result.isalpha():
        raise ValueError("currency must be a three-letter code")
    return result


def tenor(value: str) -> str:
    result = text(value, "tenor").upper()
    if not _TENOR.fullmatch(result):
        raise ValueError("tenor requires an explicit positive D/W/M/Y source label")
    return result


def pair(value: str) -> str:
    # Same oriented semantics as the existing factor registry; never invert.
    return RiskFactorKey("FX_SPOT", text(value, "FX pair")).qualifier


def _label(name: str, value: object) -> str:
    if name == "currency":
        return currency(value)
    if name == "tenor":
        return tenor(value)
    if name == "pair":
        return pair(value)
    result = text(value, name)
    if name in {"sector", "region"}:
        return result.casefold()
    if name in {"rating", "kind"}:
        return result.upper()
    return result


@dataclass(frozen=True, slots=True)
class _Move:
    lower: float
    upper: float
    coordinate_unit: ClassVar[CoordinateUnit]

    def __post_init__(self):
        lo = finite_number(self.lower, "lower movement")
        hi = finite_number(self.upper, "upper movement")
        if lo > hi:
            raise ValueError("movement lower bound exceeds upper bound")
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)


@dataclass(frozen=True, slots=True)
class BasisPoints(_Move):
    """Additive movement: +100 means +0.01 in decimal-rate/vol units."""
    coordinate_unit: ClassVar[CoordinateUnit] = "basis_points"


@dataclass(frozen=True, slots=True)
class Percent(_Move):
    """Simple relative movement: -30 means multiply a positive level by .70."""
    coordinate_unit: ClassVar[CoordinateUnit] = "percent"

    def __post_init__(self):
        _Move.__post_init__(self)
        if self.lower <= -100.0:
            raise ValueError("relative percentage movements must preserve positive levels")


@dataclass(frozen=True, slots=True)
class LogPercent(_Move):
    """Explicit continuous log movement: +10 means multiply by exp(.10)."""
    coordinate_unit: ClassVar[CoordinateUnit] = "log_percent"


StressMove = BasisPoints | Percent | LogPercent
_MOVE_TYPES = (BasisPoints, Percent, LogPercent)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Limit:
    move: StressMove
    family: ClassVar[Family]

    def __post_init__(self):
        if type(self.move) not in _MOVE_TYPES:
            raise TypeError("limit requires typed BasisPoints, Percent or LogPercent")
        for member in fields(self):
            if member.name == "move":
                continue
            value = getattr(self, member.name)
            if value is not None:
                object.__setattr__(self, member.name, _label(member.name, value))

    @property
    def selectors(self) -> tuple[tuple[str, str], ...]:
        return tuple((member.name, getattr(self, member.name)) for member in fields(self)
                     if member.name != "move" and getattr(self, member.name) is not None)


@dataclass(frozen=True, slots=True, kw_only=True)
class RatesLimit(_Limit):
    family: ClassVar[Family] = "rates"
    currency: str | None = None
    tenor: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CreditLimit(_Limit):
    family: ClassVar[Family] = "credit"
    sector: str | None = None
    rating: str | None = None
    issuer: str | None = None
    currency: str | None = None
    tenor: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class EquityLimit(_Limit):
    family: ClassVar[Family] = "equity"
    region: str | None = None
    underlying: str | None = None
    currency: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class FxLimit(_Limit):
    family: ClassVar[Family] = "fx"
    pair: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class VolatilityLimit(_Limit):
    family: ClassVar[Family] = "volatility"
    currency: str | None = None
    tenor: str | None = None
    kind: str | None = None
    pair: str | None = None
    underlying: str | None = None


StressLimit = RatesLimit | CreditLimit | EquityLimit | FxLimit | VolatilityLimit
_LIMIT_TYPES = (RatesLimit, CreditLimit, EquityLimit, FxLimit, VolatilityLimit)


@dataclass(frozen=True, slots=True)
class StressLimits:
    """Ordered authored rules. Order is for audit only, never a tie-break."""
    rules: tuple[StressLimit, ...]

    def __post_init__(self):
        rules = tuple(self.rules)
        if not rules or any(type(rule) not in _LIMIT_TYPES for rule in rules):
            raise TypeError("stress limits require nonempty typed family selectors")
        object.__setattr__(self, "rules", rules)


@dataclass(frozen=True, slots=True, kw_only=True)
class StressFactorMetadata:
    """Explicit semantic labels where the physical risk key lacks them.

    The compiler never guesses sector, rating or region from a ticker,
    currency, curve name or portfolio counterparty. A dated zero node
    requires a source tenor label only when a tenor selector needs it.
    """
    currency: str | None = None
    tenor: str | None = None
    sector: str | None = None
    rating: str | None = None
    issuer: str | None = None
    region: str | None = None
    underlying: str | None = None
    pair: str | None = None

    def __post_init__(self):
        for member in fields(self):
            value = getattr(self, member.name)
            if value is not None:
                object.__setattr__(self, member.name, _label(member.name, value))


def family_for(definition: RiskFactorDefinition) -> Family:
    key = definition.key
    if key.kind in _RATES and definition.unit in _DECIMAL_RATE_UNITS:
        return "rates"
    if key.kind in _CREDIT and definition.unit in _DECIMAL_RATE_UNITS:
        return "credit"
    if key.kind in _VOLATILITY and definition.unit in _DECIMAL_VOL_UNITS:
        return "volatility"
    if key.kind == "FX_SPOT":
        base, quote = key.qualifier.split("/")
        if definition.unit in {"quote_per_base", f"{quote}_per_{base}"}:
            return "fx"
    if key.kind == "EQUITY_SPOT":
        return "equity"
    raise ValueError(f"unsupported stress factor kind/unit: {key.kind!r}/{definition.unit!r}")


def factor_attributes(definition: RiskFactorDefinition, metadata: StressFactorMetadata):
    """Resolve only known source labels; conflicting explicit labels reject."""
    family = family_for(definition)
    key = definition.key
    attributes = {"kind": key.kind}
    if definition.currency is not None:
        attributes["currency"] = definition.currency
    if key.kind == "FX_SPOT":
        attributes["pair"] = key.qualifier
    if key.kind == "FX_VOLATILITY":
        attributes["pair"] = pair(key.qualifier)
    if key.kind == "EQUITY_SPOT":
        # EQUITY_SPOT's semantic qualifier is the actual underlying ID.
        attributes["underlying"] = key.qualifier

    def bind(name, value):
        value = _label(name, value)
        if name in attributes and attributes[name] != value:
            raise ValueError(f"conflicting {name} metadata for {key!r}")
        attributes[name] = value

    for name in ("currency", "tenor", "sector", "rating", "issuer", "region", "underlying", "pair"):
        coordinate = key.coordinate_value(name)
        if coordinate is not None:
            if key.coordinate_type(name) != "text":
                raise ValueError(f"stress {name} requires an explicit text label")
            bind(name, coordinate)
    # ORE rate/credit pillar labels explicitly name a tenor; a calendar
    # date or numerical pillar is not automatically a named tenor.
    pillar = key.coordinate_value("pillar")
    if family in {"rates", "credit"} and pillar and key.coordinate_type("pillar") == "text":
        if _TENOR.fullmatch(pillar.upper()):
            bind("tenor", pillar)
    for member in fields(metadata):
        value = getattr(metadata, member.name)
        if value is not None:
            bind(member.name, value)
    return family, attributes


def matches(limit: StressLimit, *, family: Family, attributes: dict[str, str], key: RiskFactorKey) -> bool:
    if limit.family != family:
        return False
    if any(name in attributes and attributes[name] != value for name, value in limit.selectors):
        return False
    missing = tuple(name for name, _ in limit.selectors if name not in attributes)
    if missing:
        raise ValueError(f"missing selector metadata {missing!r} for {key!r}")
    return True


def physical_level(move: StressMove, base: float, coordinate: float, *, family: Family,
                   key: RiskFactorKey) -> float:
    """Map one authored coordinate into the registry's physical level."""
    coordinate = finite_number(coordinate, "stress coordinate")
    if type(move) is BasisPoints:
        if family not in {"rates", "credit", "volatility"}:
            raise ValueError("additive basis points require decimal-rate/volatility factors")
        value = base if coordinate == 0.0 else base + coordinate * 0.0001
    else:
        if base <= 0.0:
            raise ValueError("relative/log movement requires a positive base level; use additive bp for rates")
        try:
            ratio = 1.0 + coordinate / 100.0 if type(move) is Percent else exp(coordinate / 100.0)
            value = base * ratio
        except OverflowError as exc:
            raise ValueError("stress transformation overflows physical levels") from exc
        if value <= 0.0:
            raise ValueError("relative/log movement must retain a strictly positive level")
    if (not isfinite(value) or (family in {"fx", "equity"} and value <= 0.0)
            or (family == "volatility" or key.kind == "HAZARD_RATE") and value < 0.0):
        raise ValueError(f"stress movement creates inadmissible physical level for {key!r}")
    return value


__all__ = ["BasisPoints", "Percent", "LogPercent", "RatesLimit", "CreditLimit",
           "EquityLimit", "FxLimit", "VolatilityLimit", "StressLimits",
           "StressFactorMetadata"]
