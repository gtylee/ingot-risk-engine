"""Prepare a source-bound, aliased IR par scenario for the node stress route."""
from __future__ import annotations

from dataclasses import dataclass

import QuantLib as ql

from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.risk_inputs.ore_distinct_par_stress import invert_distinct_par_stress
from ingot.adapters.risk_inputs.ore_par_instruments import par_quotes_and_pillars, resolve_par_instruments
from ingot.adapters.risk_inputs.ore_par_stress_conversion_private import (
    bind_aliased_par_stress_case, stage_private_par_stress_conversion,
)
from ingot.adapters.risk_inputs.ore_par_stress_conversion_serializer_private import (
    render_converted_par_stress, serialize_private_par_stress_conversion,
)
from ingot.adapters.risk_inputs.ore_par_stress_inputs import (
    bind_par_axes, par_factor_keys, prepare_aliased_par_stress, resolved_par_shifts, simulation_curve_source,
)
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    ORESensitivityMarket, _curve_grid, _index_curve_grid,
)
from ingot.conventions.indices import make_index
from ingot.domain import Swap
from ingot.market.build import build_market_from_snapshot
from ingot.ore_definitions.sensitivity import parse_sensitivity_xml
from ingot.sensitivity.par_instruments import RateParInstrument
from ingot.ore_definitions.stress import StressCase, parse_stress_xml
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class ParNodeStress:
    simulation: ORESensitivityMarket
    case: StressCase
    converted_xml: str
    rates: tuple[tuple[str, str, float, float], ...]


def prepare_par_node_stress(
    request, role, simulation_role, definitions, simulation_source,
    sensitivity_source, output_name, sources, source_files, *, cashflow_report=False,
) -> ParNodeStress:
    """Use native helper dates for the conversion and the final pricing grid."""
    if (not definitions.use_spreaded_term_structures or len(definitions.cases) != 1
            or request.context.base_currency != "EUR"
            or not all(isinstance(trade, Swap) and all(leg.currency == "EUR" for leg in trade.legs)
                       for trade in request.portfolio)
            or role.selected_configuration != "default" or simulation_role.selected_configuration != "default"):
        raise UnsupportedSensitivityError(
            "par node stress requires one spreaded EUR IR case, the default pricing and simulation roles, and domestic swaps")
    sensitivity = parse_sensitivity_xml(sensitivity_source.path)
    snapshot = load_market_snapshot(request, pricing_role=role, risk_factor_keys=par_factor_keys(sensitivity))
    paths = {**source_files, "stressMarketConfigFile": simulation_source.path,
             "stressSensitivityConfigFile": sensitivity_source.path}
    hashes = {name: sources.bind(path, name).sha256 for name, path in paths.items()}
    case = definitions.cases[0]
    binding = bind_par_axes(case, sensitivity, snapshot)
    currency, index = binding.currency, binding.index
    if (currency != request.context.base_currency
            or set(snapshot.currency_discount_curves) != {currency}
            or set(snapshot.index_forward_curves) != {index}):
        raise UnsupportedSensitivityError("par stress requires one selected discount and index source")
    simulation_curve_source(
        request.input_dir, simulation_source.path.name, currency=currency, index=index)
    with coupon_mode(request.use_at_par_coupons_curves):
        market = build_market_from_snapshot(request, snapshot)
    at_par = request.use_at_par_coupons_trades
    if binding.discount_reference != binding.index_reference:
        if any(len(trade.legs) != 2 or {leg.index for leg in trade.legs if leg.leg_type == "float"} != {index}
               for trade in request.portfolio):
            raise UnsupportedSensitivityError("distinct par stress requires swaps on the selected term index")
        return _prepare_distinct(case, binding, sensitivity, snapshot, market,
                                 sensitivity_source.path, source_files["conventionsFile"], at_par=at_par)
    if cashflow_report:
        raise UnsupportedSensitivityError("par stress cashflow reporting requires distinct discount and term curves")
    if any(len(trade.legs) != 1 or trade.legs[0].leg_type != "fixed" for trade in request.portfolio):
        raise UnsupportedSensitivityError("aliased par stress requires fixed legs")
    binding = bind_aliased_par_stress_case(case, sensitivity, snapshot, output_name, paths, hashes)
    with coupon_mode(at_par):
        instruments, roles = prepare_aliased_par_stress(
            binding, sensitivity, snapshot, market, sensitivity_source.path,
            source_files["conventionsFile"], at_par=at_par)
        if any(not isinstance(helper, RateParInstrument) or not helper.single_curve
               or helper.instrument not in {"DEP", "OIS"} for helper in instruments):
            raise UnsupportedSensitivityError("par node stress requires single-curve deposit and OIS helpers")
        stage, inverse = stage_private_par_stress_conversion(
            binding, instruments, market, roles, at_par=at_par,
            lower_bound=1e-8, upper_bound=10.0, accuracy=1e-8, solve_discount_ratios=True)
    converted = serialize_private_par_stress_conversion(binding, stage, asof=market.asof)
    asof = ql.Date.from_date(market.asof)
    tenors = tuple((name, ql.Period(name)) for name in converted.helper_tenors)
    dates = {name: asof + period for name, period in tenors}
    discount = _curve_grid(market, currency, tenors, dates)
    index_calendar = make_index(index, override=market.index_overrides.get(index)).fixingCalendar()
    forward = _index_curve_grid(market, index, market.forwarding_curves[index], index_calendar, tenors, dates)
    simulation = ORESensitivityMarket(market, {currency: discount}, {index: forward}, "FlatZero")
    rates = []
    for i, (discount_key, index_key) in enumerate(zip(binding.helper_keys, binding.index_helper_keys, strict=True)):
        for label, key in ((f"DiscountCurve/{currency}/{i}", discount_key), (f"IndexCurve/{index}/{i}", index_key)):
            rates.append((stage.scenario_label, label, inverse.base_quotes[discount_key], stage.recomputed_par_quotes[key]))
    return ParNodeStress(simulation, converted.definitions.cases[0], converted.content, tuple(rates))


def _prepare_distinct(case, axes, sensitivity, snapshot, market,
                      sensitivity_path, conventions_path, *, at_par):
    if (not sensitivity.use_spreaded_term_structures or case.par_cap_floor_volatilities
            or case.par_survival_probability or sensitivity.par_conversion_excludes
            or sensitivity.par_sensi_remove_fixing is not None):
        raise UnsupportedSensitivityError("distinct par stress requires spreaded IR-only par helpers")
    currency, index = axes.currency, axes.index
    specs = resolve_par_instruments(
        sensitivity_path, conventions_path, resolved_par_shifts(sensitivity, snapshot),
        market.index_overrides, base_currency=currency)
    if any(not isinstance(helper, RateParInstrument) or helper.discount_curve_name is not None
           for helper in specs):
        raise UnsupportedSensitivityError("distinct par stress requires native currency discounting for rate helpers")
    by_key = {helper.key: helper for helper in specs}
    discount = tuple(by_key[key] for key in axes.discount_keys)
    forwarding = tuple(by_key[key] for key in axes.index_keys)
    if (not discount or not forwarding
            or any(not h.single_curve or h.instrument not in {"DEP", "OIS"} for h in discount)
            or any(h.single_curve or h.instrument != "IRS" for h in forwarding)):
        raise UnsupportedSensitivityError("distinct par stress requires discount DEP/OIS and dual-curve index IRS")
    asof = ql.Date.from_date(market.asof)
    calendar = make_index(index, override=market.index_overrides.get(index)).fixingCalendar()
    with coupon_mode(at_par):
        _, pillars = par_quotes_and_pillars(specs, market, at_par=at_par, value=False)
        dates = tuple(tuple(pillars[key] for key in keys) for keys in (axes.discount_keys, axes.index_keys))
        tenors = tuple(tuple((f"{day - asof}D", ql.Period(day - asof, ql.Days)) for day in days)
                       for days in dates)
        dgrid = _curve_grid(market, currency, tenors[0])
        igrid = _index_curve_grid(market, index, market.forwarding_curves[index], calendar, tenors[1])
        simulation = ORESensitivityMarket(market, {currency: dgrid}, {index: igrid}, "FlatZero")
        result = invert_distinct_par_stress(simulation, discount, forwarding, axes.shifts, at_par=at_par)
    xml = render_converted_par_stress(
        case.name,
        ("DiscountCurves", "ccy", currency, dgrid.tenors, result.discount_shifts),
        ("IndexCurves", "index", index, igrid.tenors, result.forward_shifts))
    labels = {key: f"{family}/{qualifier}/{i}"
              for family, qualifier, keys in (("DiscountCurve", currency, axes.discount_keys),
                                               ("IndexCurve", index, axes.index_keys))
              for i, key in enumerate(keys)}
    rates = tuple((case.name, labels[key], base, shifted) for key, base, shifted in result.rates)
    return ParNodeStress(simulation, parse_stress_xml(xml).cases[0], xml, rates)
