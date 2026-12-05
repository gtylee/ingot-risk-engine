"""Resolve the supported ORE sensitivity subset to semantic risk factors."""
from __future__ import annotations

from dataclasses import dataclass

from ingot.ore_definitions.sensitivity import SensitivityDefinitions
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, QuoteKey, RiskFactorKey, RiskFactorRegistry


class UnsupportedSensitivityError(ValueError):
    """A requested shift has no proved repricing path in this slice."""


@dataclass(frozen=True, slots=True)
class ResolvedShift:
    key: RiskFactorKey
    label: OREFactorLabel
    source_key: QuoteKey | BuiltNodeKey
    representation: str
    unit: str
    currency: str | None
    domain: str
    size: float
    kind: str
    scheme: str


_FAMILIES = {"DiscountCurves": ("DISCOUNT_CURVE", "DiscountCurve"),
             "IndexCurves": ("INDEX_CURVE", "IndexCurve"),
             "FxSpots": ("FX_SPOT", "FXSpot")}


def resolve_sensitivity(definitions: SensitivityDefinitions, registry: RiskFactorRegistry,
                        layout_version: str, *, model_policy: str = "pricing_only_no_model") -> tuple[ResolvedShift, ...]:
    """Require an exact registered bucket, ORE label and supported model policy."""
    if model_policy != "pricing_only_no_model":
        raise UnsupportedSensitivityError("frozen and recalibrated model policies require a bound model snapshot")
    if (definitions.use_spreaded_term_structures or definitions.par_conversion_excludes
            or definitions.par_sensi_remove_fixing is not None
            or definitions.par_conversion_matrix_regularisation != "Silent"
            or definitions.cross_gamma_filter):
        raise UnsupportedSensitivityError("spreaded, par-conversion and cross-gamma controls are unsupported")
    resolved = []
    seen: set[RiskFactorKey] = set()
    for shift in definitions.shifts:
        if shift.family not in _FAMILIES or shift.par_conversion_xml is not None:
            raise UnsupportedSensitivityError(f"unsupported sensitivity family or par conversion: {shift.family}")
        if shift.keyed_shift_types or shift.keyed_shift_sizes or shift.keyed_shift_schemes or shift.strikes or shift.expiries or shift.terms:
            raise UnsupportedSensitivityError("keyed or multidimensional shifts are unsupported")
        kind, ore_type = _FAMILIES[shift.family]
        buckets = shift.tenors if kind in {"DISCOUNT_CURVE", "INDEX_CURVE"} else (None,)
        for bucket in buckets:
            coordinate = ({"pillar": bucket} if kind == "DISCOUNT_CURVE" else
                          {"tenor": bucket} if kind == "INDEX_CURVE" else None)
            try:
                definition = registry.resolve(kind, shift.qualifier, coordinate)
                label = registry.encode(definition.key, layout_version)
            except (KeyError, ValueError) as exc:
                raise UnsupportedSensitivityError(f"unresolved factor {shift.qualifier}/{bucket}") from exc
            if label.ore_type.casefold() != ore_type.casefold() or definition.key in seen:
                raise UnsupportedSensitivityError("ORE label mismatch or duplicate sensitivity bucket")
            seen.add(definition.key)
            if kind == "DISCOUNT_CURVE":
                if (definition.key.qualifier != "EUR" or definition.representation != "zero_rate"
                        or definition.unit != "decimal" or definition.currency != "EUR"
                        or definition.domain != "interest_rate" or not isinstance(definition.source_key, QuoteKey)):
                    raise UnsupportedSensitivityError("EUR zero-rate quote representation required")
            elif kind == "INDEX_CURVE":
                if (definition.key.qualifier != "EUR-EURIBOR-6M"
                        or definition.representation not in {"market_rate", "zero_rate"}
                        or definition.unit != "decimal" or definition.currency != "EUR"
                        or definition.domain != "interest_rate" or not isinstance(definition.source_key, QuoteKey)):
                    raise UnsupportedSensitivityError("EURIBOR-6M raw market-rate quote required")
            elif (definition.representation != "spot" or definition.unit != "quote_per_base"
                  or definition.domain != "fx" or not isinstance(definition.source_key, QuoteKey)):
                raise UnsupportedSensitivityError("oriented FX spot quote representation required")
            resolved.append(ResolvedShift(definition.key, label, definition.source_key,
                                          definition.representation, definition.unit, definition.currency,
                                          definition.domain, shift.shift_size, shift.shift_type.lower(),
                                          shift.shift_scheme.lower()))
    if not resolved:
        raise UnsupportedSensitivityError("no supported sensitivity shifts")
    return tuple(resolved)
