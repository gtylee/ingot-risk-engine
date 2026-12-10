"""Resolve the supported ORE sensitivity subset to semantic risk factors."""
from __future__ import annotations

from dataclasses import dataclass
import re

from ingot.ore_definitions.sensitivity import SensitivityDefinitions
from ingot.risk_factors import BuiltNodeKey, QuoteKey, RiskFactorKey, RiskFactorRegistry
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class _SourceProfile:
    factor_kind: str
    ore_type: str
    source_role: str
    qualifier_attribute: str
    coordinate: str | None
    representations: tuple[str, ...]
    unit: str
    domain: str


@dataclass(frozen=True, slots=True)
class ResolvedSensitivity:
    shifts: tuple[ResolvedShift, ...]
    cross_pairs: tuple[tuple[RiskFactorKey, RiskFactorKey], ...]
    compute_gamma: bool


# Keep the supported source profiles aligned with the ORE sensitivity sections
# and pricing-market roles. The bounded profiles are discount zero-rate quotes,
# index zero-rate or market-rate quotes, and direct or inverse oriented FX spots.
_PROFILES = {
    "DiscountCurves": _SourceProfile("DISCOUNT_CURVE", "DiscountCurve", "DiscountingCurves",
                                     "ccy", "pillar", ("zero_rate",), "decimal", "interest_rate"),
    "IndexCurves": _SourceProfile("INDEX_CURVE", "IndexCurve", "IndexForwardingCurves",
                                  "index", "tenor", ("zero_rate", "market_rate"), "decimal", "interest_rate"),
    "FxSpots": _SourceProfile("FX_SPOT", "FXSpot", "FxSpots",
                              "ccypair", None, ("spot",), "quote_per_base", "fx"),
    "CreditCurves": _SourceProfile("SURVIVAL_PROBABILITY", "SurvivalProbability", "DefaultCurves",
                                    "name", "pillar", ("average_hazard",), "decimal", "credit"),
}
_CURRENCY = re.compile(r"[A-Z]{3}\Z")


def resolve_sensitivity(definitions: SensitivityDefinitions, registry: RiskFactorRegistry,
                        layout_version: str, *, model_policy: str = "pricing_only_no_model") -> ResolvedSensitivity:
    """Resolve source shifts and ORE prefix-selected cross-gamma pairs."""
    if model_policy != "pricing_only_no_model":
        raise UnsupportedSensitivityError("frozen and recalibrated model policies require a bound model snapshot")
    if (definitions.use_spreaded_term_structures or definitions.par_conversion_excludes
            or definitions.par_sensi_remove_fixing is not None
            or definitions.par_conversion_matrix_regularisation != "Silent"):
        raise UnsupportedSensitivityError("spreaded and par-conversion controls are unsupported")
    resolved = []
    seen: set[RiskFactorKey] = set()
    for shift in definitions.shifts:
        profile = _PROFILES.get(shift.family)
        if shift.family == "CapFloorVolatilities":
            raise UnsupportedSensitivityError(
                "cap/floor sensitivity needs index, expiry, strike, selected quote-grid, and surface-rebuild binding")
        if profile is None or shift.par_conversion_xml is not None:
            raise UnsupportedSensitivityError(f"unsupported sensitivity family or par conversion: {shift.family}")
        if shift.keyed_shift_types or shift.keyed_shift_sizes or shift.keyed_shift_schemes or shift.strikes or shift.expiries or shift.terms:
            raise UnsupportedSensitivityError("keyed or multidimensional shifts are unsupported")
        kind = profile.factor_kind
        if shift.qualifier_attribute != profile.qualifier_attribute:
            raise UnsupportedSensitivityError("ORE sensitivity qualifier differs from source profile")
        buckets = shift.tenors if profile.coordinate is not None else (None,)
        for bucket in buckets:
            coordinate = {profile.coordinate: bucket} if profile.coordinate is not None else None
            try:
                definition = registry.resolve(kind, shift.qualifier, coordinate)
                label = registry.encode(definition.key, layout_version)
            except (KeyError, ValueError) as exc:
                raise UnsupportedSensitivityError(f"unresolved factor {shift.qualifier}/{bucket}") from exc
            if label.ore_type.casefold() != profile.ore_type.casefold() or definition.key in seen:
                raise UnsupportedSensitivityError("ORE label mismatch or duplicate sensitivity bucket")
            seen.add(definition.key)
            fx_spot_binding = None
            if kind == "DISCOUNT_CURVE":
                currency = shift.qualifier.upper()
                if (not _CURRENCY.fullmatch(currency) or shift.qualifier != currency
                        or definition.key.qualifier != currency or definition.currency != currency):
                    raise UnsupportedSensitivityError("discount curve currency differs from its ORE qualifier")
            elif kind == "INDEX_CURVE":
                currency = definition.currency
                if (currency is None or not _CURRENCY.fullmatch(currency)
                        or definition.key.qualifier != shift.qualifier):
                    raise UnsupportedSensitivityError("index factor needs explicit currency and matching configured key")
            elif kind == "SURVIVAL_PROBABILITY":
                currency = definition.currency
                if (shift.currency is None or not _CURRENCY.fullmatch(shift.currency)
                        or currency != shift.currency.upper()
                        or definition.key.qualifier != shift.qualifier):
                    raise UnsupportedSensitivityError(
                        "credit factor needs explicit source currency and matching configured obligor")
            else:
                raw_pair = shift.qualifier.upper()
                if (len(raw_pair) != 6 or not raw_pair.isascii() or not raw_pair.isalpha()
                        or definition.key.qualifier != f"{raw_pair[:3]}/{raw_pair[3:]}"
                        or definition.currency is None or not _CURRENCY.fullmatch(definition.currency)):
                    raise UnsupportedSensitivityError("FX pair or reporting currency differs from source profile")
                try:
                    fx_spot_binding = FxSpotNodeBinding.from_source_quote(
                        (raw_pair[:3], raw_pair[3:]), definition.source_key)
                except ValueError as exc:
                    raise UnsupportedSensitivityError(
                        "FX source quote must explicitly map directly or inversely to the ORE risk pair") from exc
            source_type_supported = isinstance(definition.source_key, QuoteKey) or (
                kind in {"DISCOUNT_CURVE", "INDEX_CURVE", "SURVIVAL_PROBABILITY"}
                and isinstance(definition.source_key, BuiltNodeKey))
            if (definition.representation not in profile.representations or definition.unit != profile.unit
                    or definition.domain != profile.domain or not source_type_supported):
                raise UnsupportedSensitivityError("unsupported representation, unit, domain, or source identity")
            resolved.append(ResolvedShift(definition.key, label, definition.source_key,
                                          profile.source_role,
                                          definition.representation, definition.unit, definition.currency,
                                          definition.domain, shift.shift_size, shift.shift_type.lower(),
                                          shift.shift_scheme.lower(), fx_spot_binding=fx_spot_binding))
    if not resolved:
        raise UnsupportedSensitivityError("no supported sensitivity shifts")
    pairs = _resolve_cross_gamma_pairs(definitions.cross_gamma_filter, tuple(resolved))
    return ResolvedSensitivity(tuple(resolved), pairs, definitions.compute_gamma)


def _resolve_cross_gamma_pairs(
        filters: tuple[tuple[str, str], ...], shifts: tuple[ResolvedShift, ...]
        ) -> tuple[tuple[RiskFactorKey, RiskFactorKey], ...]:
    if not filters:
        return ()
    order = {shift.key: index for index, shift in enumerate(shifts)}
    full_keys = {
        shift.key: f"{shift.label.ore_type}/{shift.label.name}/{shift.label.index}"
        for shift in shifts
    }
    pairs: list[tuple[RiskFactorKey, RiskFactorKey]] = []
    seen: set[tuple[RiskFactorKey, RiskFactorKey]] = set()
    for left_prefix, right_prefix in filters:
        left = tuple(shift.key for shift in shifts if full_keys[shift.key].startswith(left_prefix))
        right = tuple(shift.key for shift in shifts if full_keys[shift.key].startswith(right_prefix))
        if not left or not right:
            raise UnsupportedSensitivityError(
                f"cross-gamma filter matched no resolved factors: {left_prefix},{right_prefix}")
        if left_prefix == right_prefix:
            candidates = ((left[i], left[j]) for i in range(len(left)) for j in range(i + 1, len(left)))
        else:
            candidates = ((first, second) for first in left for second in right if first != second)
        for first, second in candidates:
            pair = tuple(sorted((first, second), key=order.__getitem__))
            if pair in seen:
                raise UnsupportedSensitivityError("cross-gamma filters select a duplicate factor pair")
            seen.add(pair)
            pairs.append(pair)
    return tuple(pairs)
