"""Original ORE sensitivity grid for CPI/YY swaps; direct risk only.

The shared rates/FX scenario market supplies nominal grids and aligned par
pillars. Inflation rate nodes remain explicit, unseasonalised built nodes,
never confused with par inflation quotes. The independent complete risk/par route consumes these same
source grids through ore_market_risk_inflation.
"""
from __future__ import annotations

from dataclasses import replace
from math import fsum
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.ore_inflation_market import (
    _parameters,
    build_source_inflation_portfolio,
)
from ingot.adapters.risk_inputs.ore_inflation_risk_types import InflationRiskRow, SourceInflationRiskMarket
from ingot.adapters.risk_inputs.ore_inflation_risk_config import (
    _SECTIONS, _aligned_inflation_dates, _resolve_shift, _shift_node,
)
from ingot.adapters.risk_inputs.ore_par_instruments import (
    par_controls, par_quotes_and_pillars, resolve_par_instruments,
)
from ingot.adapters.risk_inputs.ore_sensitivity_market import (
    OREDiscountCurveBump, build_ore_sensitivity_market, bump_ore_discount_curve,
)
from ingot.adapters.risk_inputs.ore_sensitivity_curve_selection import ORESensitivityCurveSelection
from ingot.adapters.risk_inputs.ore_index_sensitivity_market import (
    OREIndexCurveBump, bump_ore_index_curve,
)
from ingot.adapters.ore_swap_portfolio import _text
from ingot.adapters.ore_trade_input import _use_at_par_coupons_trades
from ingot.adapters.product_inputs.ore_inflation_swap import read_ore_inflation_swaps
from ingot.adapters.risk_inputs.market_risk_cross_gamma import cross_gamma_index_dependencies
from ingot.adapters.source_binding import bind_source_file
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import resolve_index
from ingot.errors import UnsupportedInputError
from ingot.market.native_inputs import DatedCurve
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.inflation_scenarios import sample_inflation_risk_grid
from ingot.market_types import BuiltMarket
from ingot.products.inflation_swap import _inflation_cashflows
from ingot.risk_factors import RiskFactorKey, BuiltNodeKey, OREFactorLabel
from ingot.sensitivity.types import ResolvedShift


def _nominal_ql(curve: DatedCurve):
    dates, discounts = zip(*curve.knots)
    return DiscountCurveNodes(dates, discounts).to_quantlib(
        day_counter(curve.day_count), extrapolate=curve.extrapolate)


def build_source_inflation_risk_market(
    ore_xml: Path, *, include_cross_dependencies: bool = False,
    require_trades: bool = True,
    curve_selection: ORESensitivityCurveSelection | None = None,
) -> SourceInflationRiskMarket:
    run = bind_source_file(Path(ore_xml), "ORE run")
    root = ET.fromstring(run.contents)
    setup = _parameters(root.find("Setup"))
    case_root = run.path.parent.parent if run.path.parent.name.lower() == "input" else run.path.parent
    input_dir = (case_root / setup.get("inputPath", "Input")).resolve()
    risk = _parameters(root.find("./Analytics/Analytic[@type='sensitivity']"))
    par, align = par_controls(risk)
    simulation = bind_source_file(input_dir / risk["marketConfigFile"], "simulation market")
    sensitivity = bind_source_file(input_dir / risk["sensitivityConfigFile"], "sensitivity definition")
    conventions = bind_source_file(input_dir / setup["conventionsFile"], "conventions")
    sim, sens, conv = map(lambda source: ET.fromstring(source.contents),
                          (simulation, sensitivity, conventions))
    extra_indices = ()
    if include_cross_dependencies:
        raw_portfolio = bind_source_file(input_dir / setup["portfolioFile"], "portfolio")
        contracts = read_ore_inflation_swaps(raw_portfolio.contents)
        live = {contract.floating_leg.terms.index_name for contract in contracts}
        currencies = {contract.currency for contract in contracts}
        extra_indices = tuple(sorted(cross_gamma_index_dependencies(sensitivity.path, currencies, live) - live))
    portfolio = build_source_inflation_portfolio(
        ore_xml, market_role="sensitivity", additional_projection_indices=extra_indices,
        require_trades=require_trades)
    if (run.sha256 != portfolio.source_hashes["ore_xml"]
            or conventions.sha256 != portfolio.source_hashes["conventionsFile"]):
        raise UnsupportedInputError("inflation source changed before sensitivity market construction")
    if sim.findtext("./Market/BaseCurrency") != portfolio.base_currency:
        raise UnsupportedInputError("inflation sensitivity base currency differs from source NPV currency")
    if (sens.findtext("UseSpreadedTermStructures") or "false").strip().casefold() not in {"n", "false", "0"}:
        raise UnsupportedInputError("spreaded inflation sensitivity curves are unsupported")
    excludes = sens.find("ParConversionExcludes")
    if (excludes is not None and len(excludes)
            or sens.find("ParSensiRemoveFixing") is not None
            or (sens.findtext("ParConversionMatrixRegularisation") or "Silent").strip() != "Silent"):
        raise UnsupportedInputError("selected inflation par controls alter the supported helper solve")
    engines_file = bind_source_file(input_dir / risk.get("pricingEnginesFile", setup["pricingEnginesFile"]), "risk engines")
    engines = [x for x in ET.fromstring(engines_file.contents).findall("Product") if x.get("type") == "Swap"]
    if (len(engines) != 1 or engines[0].findtext("Model") != "DiscountedCashflows"
            or engines[0].findtext("Engine") != "DiscountingSwapEngine"):
        raise UnsupportedInputError("inflation risk requires discounted swap engines")
    template = engines[0].findtext("./EngineParameters/Parameter[@name='SensitivityTemplate']")
    discount = {currency: _nominal_ql(portfolio.nominal_curves[reference])
                for currency, reference in portfolio.discount_references.items()}
    forwarding = {index: _nominal_ql(portfolio.nominal_curves[reference])
                  for index, reference in portfolio.projection_references.items()}
    fixings, shifts = {}, {}
    for trade in portfolio.trades:
        market = trade.market
        fixings.update(market.nominal_fixings)
        pairs = [("DiscountCurve", trade.contract.currency), ("IndexCurve", market.projection_index)]
        infl = market.inflation_curve
        pairs.append(("ZeroInflationCurve" if infl.kind == "ZC" else "YoYInflationCurve", infl.index_name))
        if trade.contract.currency != trade.base_currency:
            pairs.append(("FXSpot", trade.contract.currency + trade.base_currency))
        for family, name in pairs:
            shifts[(family, name)] = _resolve_shift(sens, family, name, template)
    for index in extra_indices:
        shifts[("IndexCurve", index)] = _resolve_shift(sens, "IndexCurve", index, template)
    source_market = BuiltMarket(portfolio.asof, portfolio.base_currency,
                                discount, forwarding, portfolio.fx_spots_asof, fixings, {})
    shift_specs = []
    for (family, name), shift in shifts.items():
        if family not in {"DiscountCurve", "IndexCurve"}:
            continue
        is_discount = family == "DiscountCurve"
        currency = name if is_discount else resolve_index(name).currency
        reference = (portfolio.discount_references[name] if is_discount
                     else portfolio.projection_references[name])
        curve_id = reference.rsplit("/", 1)[1]
        for position, tenor in enumerate(shift.tenors):
            key = RiskFactorKey("DISCOUNT_CURVE" if is_discount else "INDEX_CURVE", name,
                                {"pillar" if is_discount else "tenor": tenor})
            shift_specs.append(ResolvedShift(
                key, OREFactorLabel(family, name, position),
                BuiltNodeKey(f"{'discount-curve' if is_discount else 'index-curve'}/{curve_id}/{name}/{tenor}"),
                "DiscountingCurves" if is_discount else "IndexForwardingCurves",
                "zero_rate", "decimal", currency, "interest_rate",
                shift.size, shift.kind, shift.scheme,
            ))
    aligned_discount, aligned_index = {}, {}
    instruments = ()
    if align:
        instruments = resolve_par_instruments(sensitivity.path, conventions.path, shift_specs, {},
                                              base_currency=portfolio.base_currency)
        policy = (portfolio.trades[0].market.use_at_par_coupons_trades if portfolio.trades
                  else _use_at_par_coupons_trades(root.find("Setup")))
        _, pillars = par_quotes_and_pillars(instruments, source_market, at_par=policy, value=False)
        for spec in instruments:
            destination = aligned_discount if spec.key.kind == "DISCOUNT_CURVE" else aligned_index
            destination.setdefault(spec.key.qualifier, {})[spec.tenor] = pillars[spec.key]
    nominal = build_ore_sensitivity_market(
        simulation.path, source_market, curve_coupon_mode=True, required_index_names=tuple(forwarding),
        aligned_discount_dates=aligned_discount, aligned_index_dates=aligned_index,
        curve_selection=curve_selection)
    grids = {}
    for trade in portfolio.trades:
        curve = trade.market.inflation_curve
        family = "ZeroInflationCurve" if curve.kind == "ZC" else "YoYInflationCurve"
        section = _SECTIONS[family][0]
        shift = shifts[family, curve.index_name]
        config = sim.find(f"./Market/{section}")
        if config is None or curve.index_name not in tuple(n.text.strip() for n in config.findall("./Names/Name")):
            raise UnsupportedInputError("inflation index is not present in source simulation grid")
        if align:
            dates = _aligned_inflation_dates(curve, _shift_node(sens, family, curve.index_name), conv, shift.tenors)
        else:
            tenors = tuple(t.strip() for t in _text(config, "Tenors").split(","))
            if tenors != shift.tenors:
                raise UnsupportedInputError("unaligned inflation shift and simulation grids must coincide")
            dates = tuple((ql.Date.from_date(curve.asof) + ql.Period(t)).to_date() for t in tenors)
        grids[curve.curve_id] = sample_inflation_risk_grid(curve, shift.tenors, dates, aligned=align)
    hashes = {**portfolio.source_hashes, "simulation": simulation.sha256,
              "sensitivity": sensitivity.sha256, "risk_engines": engines_file.sha256}
    for source in (simulation, sensitivity, conventions, engines_file):
        if bind_source_file(source.path, "risk source").sha256 != source.sha256:
            raise UnsupportedInputError("inflation risk source changed during construction")
    gamma_raw = (sens.findtext("ComputeGamma") or "true").strip().casefold()
    if gamma_raw not in {"true", "yes", "y", "1", "false", "no", "n", "0"}:
        raise UnsupportedInputError("invalid inflation source gamma control")
    paths = {"ore_xml": run.path, "simulation_file": simulation.path,
             "sensitivity_file": sensitivity.path}
    for camel, canonical in (
        ("portfolioFile", "portfolio_file"), ("pricingEnginesFile", "pricing_engines_file"),
        ("curveConfigFile", "curve_config_file"), ("conventionsFile", "conventions_file"),
        ("marketConfigFile", "market_config_file"), ("marketDataFile", "market_data_file"),
        ("fixingDataFile", "fixing_data_file"),
    ):
        source = bind_source_file(input_dir / setup[camel], camel)
        if source.sha256 != portfolio.source_hashes[camel]:
            raise UnsupportedInputError("inflation source changed before sensitivity completion")
        paths[canonical] = source.path
    if engines_file.path != paths["pricing_engines_file"]:
        paths["sensitivity_pricing_engines_file"] = engines_file.path
    return SourceInflationRiskMarket(
        portfolio, nominal, grids, tuple(shifts.values()), align, hashes,
        paths, tuple(instruments) if par else (), tuple(shift_specs),
        gamma_raw in {"true", "yes", "y", "1"})


def price_source_inflation_direct_risk(state: SourceInflationRiskMarket) -> tuple[InflationRiskRow, ...]:
    """Direct one-factor up/down scenarios; no par-converted or cross-gamma rows."""
    rows = []
    for trade in state.portfolio.trades:
        base_trade = state.scenario_trade(trade)
        base_price = base_trade.price()
        base = base_price.npv * base_trade.local_to_base_fx
        nominal_npv = fsum(row.signed_npv for row in base_price.cashflows if row.flow_type != "Inflation")
        curve = trade.market.inflation_curve
        inflation_family = "ZeroInflationCurve" if curve.kind == "ZC" else "YoYInflationCurve"
        relevant = {("DiscountCurve", trade.contract.currency),
                    ("IndexCurve", trade.market.projection_index), (inflation_family, curve.index_name)}
        if trade.contract.currency != trade.base_currency:
            relevant.add(("FXSpot", trade.contract.currency + trade.base_currency))
        for shift in state.shifts:
            if (shift.family, shift.name) not in relevant:
                continue
            for i, tenor in enumerate(shift.tenors):
                scenario = []
                for direction in ("up", "down"):
                    signed = shift.size if direction == "up" else -shift.size
                    bumped_size = shift.size
                    if shift.family == "DiscountCurve":
                        market = bump_ore_discount_curve(state.nominal, OREDiscountCurveBump(
                            shift.name, tenor, shift.tenors, shift.size, shift.kind, direction))
                        candidate = state.scenario_trade(trade, nominal=market)
                    elif shift.family == "IndexCurve":
                        market = bump_ore_index_curve(state.nominal, OREIndexCurveBump(
                            shift.name, tenor, shift.tenors, shift.size, shift.kind, direction))
                        candidate = state.scenario_trade(trade, nominal=market)
                    elif shift.family == "FXSpot":
                        fx = trade.local_to_base_fx
                        bumped_size = shift.size * fx if shift.kind == "relative" else shift.size
                        if fx + bumped_size * (1 if direction == "up" else -1) <= 0:
                            raise UnsupportedInputError("FX risk node must remain positive")
                        candidate = state.scenario_trade(
                            trade, fx=fx + bumped_size * (1 if direction == "up" else -1))
                    else:
                        bumped = state.inflation_grids[curve.curve_id].bump(tenor, signed)
                        candidate = state.scenario_trade(trade, inflation_curve=bumped)
                    # An inflation-only shift changes neither floating
                    # cashflows nor their discounting. FX conversion does not
                    # alter the local swap value. Reuse those base results.
                    if shift.family == "FXSpot":
                        local = base_price.npv
                    elif shift.family == inflation_family:
                        local = nominal_npv + fsum(
                            row.signed_npv for row in _inflation_cashflows(candidate.contract, candidate.market))
                    else:
                        local = candidate.price().npv
                    scenario.append(local * candidate.local_to_base_fx)
                rows.append(InflationRiskRow(
                    trade.contract.trade_id, f"{shift.family}/{shift.name}/{i}/{tenor}",
                    base, bumped_size, scenario[0], scenario[1],
                    scenario[0] - base, scenario[0] + scenario[1] - 2 * base,
                ))
    return tuple(rows)
