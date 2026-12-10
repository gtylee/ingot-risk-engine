"""Source- and role-bound factor resolution for ORE ``xvaSensitivity``."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping

from ingot.conventions.indices import resolve_index
from ingot.risk_factors import (
    BuiltNodeKey, OREFactorLabel, ORELayout, ORELayoutEntry, QuoteKey,
    RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry,
)
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError
from ingot.ore_definitions.sensitivity import SensitivityDefinitions


_CURRENCY = re.compile(r"[A-Z]{3}\Z")
_PROFILES = {
    "DiscountCurves": ("DISCOUNT_CURVE", "DiscountCurve", "DiscountingCurves", "ccy",
                       "zero_rate", "decimal", "interest_rate"),
    "IndexCurves": ("INDEX_CURVE", "IndexCurve", "IndexForwardingCurves", "index",
                    "zero_rate", "decimal", "interest_rate"),
    "FxSpots": ("FX_SPOT", "FXSpot", "FxSpots", "ccypair",
                "spot", "quote_per_base", "fx"),
    "CreditCurves": ("SURVIVAL_PROBABILITY", "SurvivalProbability", "DefaultCurves", "name",
                     "average_hazard", "decimal", "credit"),
    "SwaptionVolatilities": ("SWAPTION_VOLATILITY", "SwaptionVolatility", "SwaptionVolatilities",
                              "key", "normal_volatility", "decimal", "rate"),
    "FxVolatilities": ("FX_VOLATILITY", "FXVolatility", "FxVolatilities", "ccypair",
                       "black_volatility", "decimal", "fx"),
}


@dataclass(frozen=True, slots=True)
class OreXvaSensitivity:
    """Resolved XVA factor axes plus native spread/par controls kept intact."""

    shifts: tuple[ResolvedShift, ...]
    registry: RiskFactorRegistry
    layout_version: str
    compute_gamma: bool
    use_spreaded_term_structures: bool
    source_definitions: SensitivityDefinitions


def _role_map(assembly, section: str) -> Mapping[str, str]:
    role = assembly.roles.get("pricing")
    if role is None:
        raise UnsupportedSensitivityError("XVA factor selection requires its pricing market role")
    selected = role.selector.objects.get(section)
    if selected is None:
        raise UnsupportedSensitivityError(f"XVA pricing role omits {section}")
    return selected.values


def _one_bucket(source, family: str) -> tuple[str, ...]:
    if source.keyed_shift_types or source.keyed_shift_sizes or source.keyed_shift_schemes:
        raise UnsupportedSensitivityError("keyed XVA sensitivity overrides are unsupported")
    if family in {"DiscountCurves", "IndexCurves", "CreditCurves"}:
        buckets = source.tenors
    elif family == "FxSpots":
        buckets = ()
    elif family == "SwaptionVolatilities":
        if len(source.expiries) != 1 or len(source.terms) != 1 or source.strikes != (0.0,):
            raise UnsupportedSensitivityError(
                "XVA swaption volatility supports one expiry, term and ATM strike bucket")
        buckets = (source.expiries[0], source.terms[0], "ATM")
    elif family == "FxVolatilities":
        if len(source.expiries) != 1 or source.strikes != (0.0,):
            raise UnsupportedSensitivityError(
                "XVA FX volatility supports one expiry and ATM strike bucket")
        buckets = (source.expiries[0], "ATM")
    else:
        raise UnsupportedSensitivityError(f"unsupported xvaSensitivity family {family}")
    if family not in {"FxSpots", "SwaptionVolatilities", "FxVolatilities"} and not buckets:
        raise UnsupportedSensitivityError(f"XVA sensitivity {family} has no configured buckets")
    return tuple(buckets)


def _selected_reference(assembly, section: str, name: str) -> str:
    reference = _role_map(assembly, section).get(name)
    if not isinstance(reference, str) or not reference:
        raise UnsupportedSensitivityError(f"XVA source role does not select {section}/{name}")
    return reference


def _selected_fx_spot_reference(assembly, node_pair: str) -> str:
    values = _role_map(assembly, "FxSpots")
    matches = [reference for pair, reference in values.items()
               if isinstance(pair, str) and len(pair) == 6
               and pair.isascii() and pair.isalpha()
               and {pair[:3], pair[3:]} == {node_pair[:3], node_pair[3:]}]
    if len(matches) != 1:
        raise UnsupportedSensitivityError(
            f"XVA FX spot node {node_pair} must map to one direct or inverse pricing quote")
    return matches[0]


def resolve_xva_sensitivity(
    definitions: SensitivityDefinitions, assembly, *, base_currency: str,
) -> OreXvaSensitivity:
    """Resolve supported classic XVA source factors without converting to par.

    ``ParConversion`` XML and ``UseSpreadedTermStructures`` are retained for
    the XVA-specific state builder.  This function deliberately does not alter
    the shared pricing-only ``resolve_sensitivity`` contract.
    """
    if not isinstance(definitions, SensitivityDefinitions):
        raise TypeError("typed ORE sensitivity definitions are required")
    if not isinstance(base_currency, str) or not _CURRENCY.fullmatch(base_currency):
        raise UnsupportedSensitivityError("xvaSensitivity needs an explicit source base currency")
    if (definitions.par_sensi_remove_fixing is not None
            or definitions.par_conversion_matrix_regularisation != "Silent"
            or definitions.par_conversion_excludes):
        raise UnsupportedSensitivityError("unsupported xvaSensitivity par-conversion controls")
    if definitions.cross_gamma_filter:
        raise UnsupportedSensitivityError("xvaSensitivity cross gamma is outside this single-factor scope")

    selected: list[tuple[RiskFactorDefinition, OREFactorLabel]] = []
    pending: list[tuple[object, str]] = []
    seen: set[RiskFactorKey] = set()
    for source in definitions.shifts:
        profile = _PROFILES.get(source.family)
        if profile is None:
            raise UnsupportedSensitivityError(f"unsupported xvaSensitivity family {source.family}")
        kind, ore_type, role, qualifier_attribute, representation, unit, domain = profile
        if source.qualifier_attribute != qualifier_attribute:
            raise UnsupportedSensitivityError("xvaSensitivity qualifier differs from its source family")
        buckets = _one_bucket(source, source.family)
        ref: str | None = None
        quote_source = None
        currency = source.currency
        if source.family == "DiscountCurves":
            if source.qualifier != source.qualifier.upper() or not _CURRENCY.fullmatch(source.qualifier):
                raise UnsupportedSensitivityError("discount curve sensitivity needs an exact currency key")
            ref = _selected_reference(assembly, role, source.qualifier)
            currency = source.qualifier
        elif source.family == "IndexCurves":
            ref = _selected_reference(assembly, role, source.qualifier)
            try:
                currency = resolve_index(source.qualifier).currency
            except ValueError as exc:
                raise UnsupportedSensitivityError(
                    f"XVA index factor has unsupported source conventions: {source.qualifier}") from exc
        elif source.family == "FxSpots":
            pair = source.qualifier.upper()
            if (len(pair) != 6 or not pair.isascii() or not pair.isalpha()
                    or source.qualifier != pair):
                raise UnsupportedSensitivityError("FX spot factor needs a canonical six-letter pair")
            ref = _selected_fx_spot_reference(assembly, pair)
            market = assembly.ccs_calibration_market
            spot = market.fx_spots.get(ref) if market is not None else None
            if spot is None:
                raise UnsupportedSensitivityError("FX spot factor lacks its selected source quote binding")
            quote_source = QuoteKey(spot.quote_id)
            currency = base_currency
        elif source.family == "CreditCurves":
            ref = _selected_reference(assembly, role, source.qualifier)
            parts = ref.split("/")
            if len(parts) != 3 or parts[0] != "Default":
                raise UnsupportedSensitivityError("credit factor differs from selected default curve")
            if source.currency is None or parts[1] != source.currency.upper():
                raise UnsupportedSensitivityError("credit factor currency differs from selected default curve")
            currency = parts[1]
        elif source.family == "SwaptionVolatilities":
            currency = (source.qualifier or "").upper()
            ref = _selected_reference(assembly, role, currency)
            market = assembly.ccs_calibration_market
            if market is None or ref not in market.swaption_surfaces:
                raise UnsupportedSensitivityError("swaption factor lacks its selected calibration surface")
        else:
            raw_pair = source.qualifier.upper()
            if (len(raw_pair) != 6 or not raw_pair.isascii() or not raw_pair.isalpha()
                    or source.qualifier != raw_pair):
                raise UnsupportedSensitivityError("FX volatility needs a canonical six-letter pair")
            ref = _selected_reference(assembly, role, raw_pair)
            market = assembly.ccs_calibration_market
            if market is None or ref not in market.fx_vol_surfaces:
                raise UnsupportedSensitivityError("FX volatility factor lacks its selected calibration surface")

        if source.family in {"DiscountCurves", "IndexCurves", "CreditCurves"}:
            key_buckets = tuple((bucket,) for bucket in buckets)
        elif source.family == "FxSpots":
            key_buckets = ((),)
        elif source.family == "SwaptionVolatilities":
            key_buckets = (buckets,)
        else:
            key_buckets = (buckets,)

        for position, bucket in enumerate(key_buckets):
            if source.family == "FxSpots":
                pair = source.qualifier.upper()
                key = RiskFactorKey(kind, f"{pair[:3]}/{pair[3:]}")
                source_key = quote_source
            elif source.family == "DiscountCurves":
                key = RiskFactorKey(kind, source.qualifier, {"pillar": bucket[0]})
                source_key = BuiltNodeKey(f"discount-curve/{ref.rsplit('/', 1)[-1]}/{source.qualifier}/{bucket[0]}")
            elif source.family == "IndexCurves":
                key = RiskFactorKey(kind, source.qualifier, {"tenor": bucket[0]})
                source_key = BuiltNodeKey(f"index-curve/{ref.rsplit('/', 1)[-1]}/{source.qualifier}/{bucket[0]}")
            elif source.family == "CreditCurves":
                key = RiskFactorKey(kind, source.qualifier, {"pillar": bucket[0]})
                source_key = BuiltNodeKey(f"DefaultCurves/{source.qualifier}/{bucket[0]}")
            elif source.family == "SwaptionVolatilities":
                expiry, term, strike = bucket
                key = RiskFactorKey(kind, currency, {"expiry": expiry, "term": term, "strike": strike})
                source_key = BuiltNodeKey(f"swaption-volatility/{ref}/{expiry}/{term}/{strike}")
            else:
                expiry, strike = bucket
                pair = f"{source.qualifier[:3]}/{source.qualifier[3:]}"
                key = RiskFactorKey(kind, pair, {"expiry": expiry, "strike": strike})
                source_key = BuiltNodeKey(f"fx-volatility/{ref}/{source.qualifier}/{expiry}/{strike}")
            if key in seen or source_key is None:
                raise UnsupportedSensitivityError("duplicate or incomplete XVA source factor binding")
            seen.add(key)
            label_name = source.qualifier.upper()
            label_index = (0 if source.family in {"SwaptionVolatilities", "FxVolatilities"}
                           else position)
            definition = RiskFactorDefinition(key, representation, unit, currency, domain, source_key)
            label = OREFactorLabel(ore_type, label_name, label_index)
            selected.append((definition, label))
            pending.append((source, source.family))

    if not selected:
        raise UnsupportedSensitivityError("xvaSensitivity has no supported factor states")
    layout_version = "ore-xva-configured-factors-v1"
    registry = RiskFactorRegistry(
        (definition for definition, _ in selected),
        (ORELayout(layout_version, tuple(ORELayoutEntry(label, definition.key)
                                     for definition, label in selected)),),
    )
    resolved: list[ResolvedShift] = []
    for (source, family), (definition, label) in zip(
            pending, selected, strict=True):
        binding = None
        if family == "FxSpots":
            pair = source.qualifier.upper()
            binding = FxSpotNodeBinding.from_source_quote((pair[:3], pair[3:]), definition.source_key)
        resolved.append(ResolvedShift(
            definition.key, label, definition.source_key, role, definition.representation,
            definition.unit, definition.currency, definition.domain,
            source.shift_size, source.shift_type.casefold(), source.shift_scheme.casefold(),
            fx_spot_binding=binding,
        ))
    return OreXvaSensitivity(tuple(resolved), registry, layout_version,
                             definitions.compute_gamma, definitions.use_spreaded_term_structures,
                             definitions)


__all__ = ["OreXvaSensitivity", "resolve_xva_sensitivity"]
