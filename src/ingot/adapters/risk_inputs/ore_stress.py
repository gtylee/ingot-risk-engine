"""Resolve the executable raw-quote subset of ORE stress definitions."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import re

from ingot.ore_definitions.stress import StressCase, StressDefinitions
from ingot.risk_factors import OREFactorLabel, QuoteKey, RiskFactorKey, RiskFactorRegistry
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class ResolvedStressShift:
    key: RiskFactorKey
    label: OREFactorLabel
    source_key: QuoteKey
    source_role: str
    representation: str
    unit: str
    currency: str | None
    domain: str
    shift_type: str
    amount: float


@dataclass(frozen=True, slots=True)
class ResolvedStressCase:
    name: str
    shifts: tuple[ResolvedStressShift, ...]


@dataclass(frozen=True, slots=True)
class _Profile:
    kind: str
    ore_type: str
    role: str
    qualifier_attribute: str
    coordinate: str | None
    representations: tuple[str, ...]
    unit: str
    domain: str


_PROFILES = {
    "DiscountCurves": _Profile("DISCOUNT_CURVE", "DiscountCurve", "DiscountingCurves",
                               "ccy", "pillar", ("zero_rate",), "decimal", "interest_rate"),
    "IndexCurves": _Profile("INDEX_CURVE", "IndexCurve", "IndexForwardingCurves",
                            "index", "tenor", ("zero_rate", "market_rate"), "decimal", "interest_rate"),
    "FxSpots": _Profile("FX_SPOT", "FXSpot", "FxSpots", "ccypair", None,
                        ("spot",), "quote_per_base", "fx"),
}
_CURRENCY = re.compile(r"[A-Z]{3}\Z")


def resolve_stress_case(definitions: StressDefinitions, name: str,
                        registry: RiskFactorRegistry,
                        layout_version: str) -> ResolvedStressCase:
    """Bind one complete stress case to exact registered raw quote factors.

    This supports direct zero-rate curve quotes and oriented FX spot quotes.
    Par shifts, spreaded structures, volatility surfaces, and other families
    require different repricing inputs and therefore fail closed.
    """
    if (not isinstance(registry, RiskFactorRegistry) or not isinstance(layout_version, str)
            or not layout_version.strip()):
        raise UnsupportedSensitivityError("an explicit registry and ORE layout are required")
    if definitions.use_spreaded_term_structures:
        raise UnsupportedSensitivityError("spreaded stress structures are unsupported")
    matches = [case for case in definitions.cases if case.name == name]
    if len(matches) != 1:
        raise UnsupportedSensitivityError(f"stress case {name!r} must identify exactly one source case")
    case = matches[0]
    if case.par_ir_curves or case.par_cap_floor_volatilities or case.par_survival_probability:
        raise UnsupportedSensitivityError("par stress shifts require source-bound conversion adapters")

    resolved: list[ResolvedStressShift] = []
    seen: set[RiskFactorKey] = set()
    source_keys: set[str] = set()
    for source in case.shifts:
        profile = _PROFILES.get(source.family)
        if profile is None:
            if source.family == "CapFloorVolatilities":
                raise UnsupportedSensitivityError(
                    "cap/floor stress requires an index, expiry, strike, quote grid, and surface rebuild")
            raise UnsupportedSensitivityError(f"unsupported stress family {source.family}")
        if source.qualifier_attribute != profile.qualifier_attribute:
            raise UnsupportedSensitivityError("stress qualifier differs from the source profile")
        if profile.coordinate is None:
            buckets = ((None, source.values[0]),) if len(source.values) == 1 else ()
        else:
            labels = source.tenors
            buckets = tuple(zip(labels, source.values)) if len(labels) == len(source.values) else ()
        if not buckets:
            raise UnsupportedSensitivityError("stress bucket values do not match their declared coordinates")
        for coordinate_value, amount in buckets:
            coordinate = ({profile.coordinate: coordinate_value}
                          if profile.coordinate is not None else None)
            try:
                definition = registry.resolve(profile.kind, source.qualifier, coordinate)
                label = registry.encode(definition.key, layout_version)
            except (KeyError, ValueError) as exc:
                raise UnsupportedSensitivityError(
                    f"unresolved stress factor {source.qualifier}/{coordinate_value}") from exc
            if (definition.key in seen or label.ore_type.casefold() != profile.ore_type.casefold()
                    or not isinstance(definition.source_key, QuoteKey)):
                raise UnsupportedSensitivityError("duplicate, mismatched, or non-quote stress factor")
            seen.add(definition.key)
            source_id = definition.source_key.value
            if source_id in source_keys:
                raise UnsupportedSensitivityError("one raw quote cannot represent multiple stress factors")
            source_keys.add(source_id)
            if (definition.representation not in profile.representations
                    or definition.unit != profile.unit or definition.domain != profile.domain):
                raise UnsupportedSensitivityError("unsupported stress source representation or unit")
            if profile.kind == "DISCOUNT_CURVE":
                currency = source.qualifier
                if (not _CURRENCY.fullmatch(currency) or definition.currency != currency
                        or definition.key.qualifier != currency):
                    raise UnsupportedSensitivityError("discount stress currency is not source-bound")
            elif profile.kind == "INDEX_CURVE":
                currency = definition.currency
                if (currency is None or not _CURRENCY.fullmatch(currency)
                        or definition.key.qualifier != source.qualifier):
                    raise UnsupportedSensitivityError("index stress needs a configured currency and index key")
            else:
                pair = source.qualifier.upper()
                if (len(pair) != 6 or not pair.isascii() or not pair.isalpha()
                        or pair[:3] == pair[3:]
                        or definition.key.qualifier != f"{pair[:3]}/{pair[3:]}"
                        or definition.currency is None or not _CURRENCY.fullmatch(definition.currency)):
                    raise UnsupportedSensitivityError("FX stress pair or reporting currency is not source-bound")
            if not isfinite(amount):
                raise UnsupportedSensitivityError("stress amount must be finite")
            resolved.append(ResolvedStressShift(
                definition.key, label, definition.source_key, profile.role,
                definition.representation, definition.unit, definition.currency,
                definition.domain, source.shift_type, amount))
    if not resolved:
        raise UnsupportedSensitivityError("stress case has no supported raw quote shifts")
    return ResolvedStressCase(case.name, tuple(resolved))
