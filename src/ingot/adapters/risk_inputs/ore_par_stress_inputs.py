"""Prepare the selected native-helper axes for aliased rates par stress."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.risk_inputs.market_risk_scope import _safe_input_file
from ingot.adapters.risk_inputs.ore_par_instruments import par_quotes_and_pillars, resolve_par_instruments
from ingot.adapters.risk_inputs.ore_zero_to_par_private import SpreadedParCurveRole
from ingot.errors import UnsupportedInputError
from ingot.market_builders.spreaded_stress_curve import SpreadedStressCurve
from ingot.ore_definitions.xml_reader import SimulationXmlError, parse_simulation_xml
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift


@dataclass(frozen=True, slots=True)
class ParStressAxes:
    currency: str
    index: str
    discount_reference: str
    index_reference: str
    discount_keys: tuple[RiskFactorKey, ...]
    index_keys: tuple[RiskFactorKey, ...]
    shifts: Mapping[RiskFactorKey, float]


def bind_par_axes(case, sensitivity, market) -> ParStressAxes:
    """Bind the two explicitly requested rate axes to their selected sources."""
    definitions = tuple(sensitivity.shifts)
    discounts = tuple(item for item in definitions if item.family == "DiscountCurves")
    indices = tuple(item for item in definitions if item.family == "IndexCurves")
    if (len(definitions) != 2 or len(discounts) != 1 or len(indices) != 1
            or not discounts[0].par_conversion_xml or not indices[0].par_conversion_xml):
        raise UnsupportedInputError("par stress requires one discount/index pair with explicit par helpers")
    discount, index = discounts[0], indices[0]
    currency = discount.qualifier
    if discount.shift_type != "Absolute" or index.shift_type != "Absolute":
        raise UnsupportedInputError("private conversion accepts absolute par targets only")
    role = market.selected_market_role
    references = []
    for group, qualifier, curve_id in (
        ("DiscountingCurves", currency, market.currency_discount_curves.get(currency)),
        ("IndexForwardingCurves", index.qualifier, market.index_forward_curves.get(index.qualifier)),
    ):
        selected = role.objects.get(group) if role else None
        reference = f"Yield/{currency}/{curve_id}"
        curve = market.curve_specs.get(curve_id)
        if curve is None or curve.currency != currency or selected is None or selected.values.get(qualifier) != reference:
            raise UnsupportedInputError(f"par stress has no selected same-currency {group} source for {qualifier}")
        references.append(reference)

    shifts = {(item.family, item.qualifier): item for item in case.shifts}
    ds = shifts.get(("DiscountCurves", currency))
    ix = shifts.get(("IndexCurves", index.qualifier))
    if len(case.shifts) != 2 or ds is None or ix is None:
        raise UnsupportedInputError("stress must contain only the bound discount and index axes")
    if any(shift.shift_type != "Absolute" or shift.tenors != source.tenors
           or len(shift.values) != len(source.tenors)
           for shift, source in ((ds, discount), (ix, index))):
        raise UnsupportedInputError("absolute stress buckets must align with their par helper axes")
    helper_keys, index_keys = (
        tuple(RiskFactorKey(kind, definition.qualifier, {coordinate: tenor}) for tenor in definition.tenors)
        for definition, kind, coordinate in ((discount, "DISCOUNT_CURVE", "pillar"),
                                              (index, "INDEX_CURVE", "tenor"))
    )
    target_shifts = {**dict(zip(helper_keys, ds.values, strict=True)),
                     **dict(zip(index_keys, ix.values, strict=True))}
    return ParStressAxes(currency, index.qualifier, *references, helper_keys, index_keys, target_shifts)


def bind_aliased_par_axes(case, sensitivity, market) -> ParStressAxes:
    """Require equal absolute targets on two roles for one selected curve."""
    axes = bind_par_axes(case, sensitivity, market)
    if axes.discount_reference != axes.index_reference:
        raise UnsupportedInputError("discount/index source curves are not the same selected alias")
    discount, index = sensitivity.shifts
    if discount.par_conversion_xml != index.par_conversion_xml:
        raise UnsupportedInputError("private conversion requires one discount/index pair with shared par helpers")
    if discount.tenors != index.tenors or not discount.tenors:
        raise UnsupportedInputError("discount/index helper axes must have the same explicit tenor grid")
    if tuple(axes.shifts[key] for key in axes.discount_keys) != tuple(axes.shifts[key] for key in axes.index_keys):
        raise UnsupportedInputError("absolute stress buckets must align and agree across curve aliases")
    return axes


def par_factor_keys(definitions) -> tuple[RiskFactorKey, ...]:
    result = []
    for definition in definitions.shifts:
        if definition.family == "DiscountCurves":
            kind, coordinate = "DISCOUNT_CURVE", "pillar"
        elif definition.family == "IndexCurves":
            kind, coordinate = "INDEX_CURVE", "tenor"
        else:
            raise UnsupportedInputError("parStressConversion contains a non-rate source axis")
        result.extend(RiskFactorKey(kind, definition.qualifier, {coordinate: tenor})
                      for tenor in definition.tenors)
    return tuple(result)


def resolved_par_shifts(definitions, snapshot) -> tuple[ResolvedShift, ...]:
    result = []
    for definition in definitions.shifts:
        if definition.family == "DiscountCurves":
            kind, ore_type, coordinate, source_role = (
                "DISCOUNT_CURVE", "DiscountCurve", "pillar", "DiscountingCurves")
        elif definition.family == "IndexCurves":
            kind, ore_type, coordinate, source_role = (
                "INDEX_CURVE", "IndexCurve", "tenor", "IndexForwardingCurves")
        else:
            raise UnsupportedInputError("parStressConversion contains a non-rate source axis")
        currency = definition.currency
        if not currency and definition.family == "DiscountCurves":
            currency = definition.qualifier.upper()
        if not currency and definition.family == "IndexCurves":
            curve_id = snapshot.index_forward_curves.get(definition.qualifier)
            curve = snapshot.curve_specs.get(curve_id) if curve_id else None
            currency = curve.currency if curve is not None else None
        if not currency:
            raise UnsupportedInputError("parStressConversion selected factor has no source currency")
        for index, tenor in enumerate(definition.tenors):
            key = RiskFactorKey(kind, definition.qualifier, {coordinate: tenor})
            result.append(ResolvedShift(
                key, OREFactorLabel(ore_type, definition.qualifier, index),
                BuiltNodeKey(f"source:{definition.family}:{definition.qualifier}:{tenor}"), source_role,
                "zero_rate", "decimal", currency, "interest_rate",
                definition.shift_size, definition.shift_type.casefold(),
                definition.shift_scheme.casefold(),
            ))
    return tuple(result)


def prepare_aliased_par_stress(request, sensitivity, snapshot, base,
                               sensitivity_path, conventions_path, *, at_par):
    """Bind the solver grid to helper dates, including dates between source nodes."""
    currency = request.discount_qualifier
    shifts = resolved_par_shifts(sensitivity, snapshot)
    instruments = resolve_par_instruments(
        sensitivity_path, conventions_path, shifts, snapshot.index_overrides, base_currency=currency)
    if any(not hasattr(item, "key") for item in instruments):
        raise UnsupportedInputError("parStressConversion contains an unsupported par helper")
    discount_curve = base.discount_curves.get(currency)
    if discount_curve is None:
        raise UnsupportedInputError("selected EUR discount curve is unavailable")
    asof = ql.Date(base.asof.day, base.asof.month, base.asof.year)
    _, pillars = par_quotes_and_pillars(instruments, base, at_par=at_par)
    grid_dates = tuple(sorted(set(pillars.values())))
    if not grid_dates or grid_dates[0] <= asof:
        raise UnsupportedInputError("parStressConversion helper grid is empty or nonpositive")
    day_counter = discount_curve.dayCounter()
    grid_times = tuple(float(day_counter.yearFraction(asof, day)) for day in grid_dates)
    grid_discounts = tuple(float(discount_curve.discount(day)) for day in grid_dates)
    shift_times = tuple(float(day_counter.yearFraction(asof, day))
                        for day in (pillars[key] for key in request.helper_keys))
    query_dates = tuple(asof + days for days in range((grid_dates[-1] - asof) + 1))
    query_times = tuple(float(day_counter.yearFraction(asof, day)) for day in query_dates)
    query_discounts = tuple(float(discount_curve.discount(day)) for day in query_dates)
    provenance = base.provenance.get(f"discount:{currency}", {})
    source_hashes = provenance.get("source_sha256", {})
    curve_hash = next(iter(source_hashes.values()), None)
    if not isinstance(curve_hash, str):
        raise UnsupportedInputError("selected EUR curve has no source digest")
    state = SpreadedStressCurve(
        request.discount_curve_reference, curve_hash, grid_times, grid_discounts,
        shift_times, tuple(0.0 for _ in shift_times), "Absolute", query_times,
        query_discounts, "LogLinear", "FlatZero",
    )
    curve_roles = (
        SpreadedParCurveRole("discount", request.discount_qualifier, state, query_dates),
        SpreadedParCurveRole("forward", request.index_qualifier, state, query_dates),
    )
    return instruments, curve_roles


def simulation_curve_source(input_dir: Path, filename: str, *, currency: str,
                             index: str, supported_tenors: tuple[str, ...] | None = None):
    """Bind the exact selected ORE simulation-market curve configuration.

    The public pilot implements only the pinned native default curve
    configuration: one EUR currency, one selected named index, and the
    LogLinear/FlatZero curve policy used by the spreaded evaluator.
    """
    path = _safe_input_file(input_dir, filename, "parStressConversion simulation market")
    try:
        root = ET.parse(path).getroot()
        if root.tag != "Simulation":
            raise UnsupportedInputError("parStressConversion marketConfigFile must have a Simulation root")
        if tuple(child.tag for child in root) != ("Market",):
            raise UnsupportedInputError(
                "parStressConversion supports only a standalone Simulation Market block")
        market_node = root.find("./Market")
        if market_node is None:
            raise UnsupportedInputError("parStressConversion simulation source has no Market")
        allowed_market_nodes = {
            "BaseCurrency", "Currencies", "YieldCurves", "Indices", "BenchmarkCurves", "CurveAlgebra",
        }
        if any(child.tag not in allowed_market_nodes for child in market_node):
            raise UnsupportedInputError("parStressConversion simulation Market contains an unrepresented subblock")
        curve_nodes = market_node.findall("./YieldCurves/Configuration")
        if len(curve_nodes) != 1 or curve_nodes[0].get("curve") not in (None, ""):
            raise UnsupportedInputError(
                "parStressConversion supports only the implicit default YieldCurves configuration")
        algebra_nodes = market_node.findall("./CurveAlgebra")
        if any(node.attrib or list(node) or (node.text or "").strip() for node in algebra_nodes):
            raise UnsupportedInputError("parStressConversion does not represent populated CurveAlgebra rules")
        benchmark_nodes = market_node.findall("./BenchmarkCurves")
        if any(node.attrib or list(node) or (node.text or "").strip() for node in benchmark_nodes):
            raise UnsupportedInputError("parStressConversion does not represent populated BenchmarkCurves")
        definitions = parse_simulation_xml(root)
    except (OSError, ET.ParseError, SimulationXmlError) as exc:
        raise UnsupportedInputError(f"parStressConversion simulation source is invalid: {exc}") from exc
    market = definitions.market
    if market is None:
        raise UnsupportedInputError("parStressConversion simulation source has no Market")
    if market.base_currency != currency or market.currencies != (currency,) or market.indices != (index,):
        raise UnsupportedInputError(
            "parStressConversion simulation market roles do not exactly match its EUR discount and named index axes")
    if len(market.yield_curve_configurations) != 1:
        raise UnsupportedInputError("parStressConversion supports one default simulation YieldCurves configuration")
    curve = market.yield_curve_configurations[0]
    if curve.curve != "default" or not curve.tenors:
        raise UnsupportedInputError("parStressConversion needs an explicit default simulation curve tenor grid")
    simulation_tenors = tuple(item.source.upper() for item in curve.tenors)
    if len(set(simulation_tenors)) != len(simulation_tenors):
        raise UnsupportedInputError("parStressConversion simulation curve tenors must be unique")
    if supported_tenors is not None and not set(simulation_tenors) <= set(supported_tenors):
        raise UnsupportedInputError(
            "parStressConversion simulation curve tenors must be represented by the selected sensitivity axes")
    if curve.interpolation != "LogLinear" or curve.extrapolation != "FlatZero":
        raise UnsupportedInputError(
            "parStressConversion supports only the source-selected LogLinear/FlatZero simulation curve")
    return path, curve.interpolation, curve.extrapolation
