"""Bind a fixed native equity model to selected ordinary/scenario roles."""
from __future__ import annotations

from hashlib import sha256
from math import isclose
from types import MappingProxyType
from xml.etree import ElementTree as ET

from ingot.adapters.model_inputs.ore_fixed_equity_extension import resolve_fixed_equity_extension
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention
from ingot.adapters.product_inputs.exposure_trade_partition import (
    ExposureTradeKind, partition_exposure_portfolio, require_exposure_engine,
    source_portfolio_root,
)
from ingot.adapters.report_inputs.equity_linear_market import read_equity_linear_market
from ingot.adapters.report_inputs.equity_linear_source import (
    EquityLinearSource, _fields, _portfolio, _text_fields,
)
from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import ExposureCCSLgmRun
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import ExposureLinearCalibratedRun
from ingot.adapters.scenario_inputs.ore_exposure_lgm_market import build_ore_lgm_scenario_market
from ingot.adapters.scenario_inputs.ore_exposure_model import load_ore_exposure_model
from ingot.adapters.scenario_inputs.ore_exposure_paths import (
    OreExposureScenarioMarket, _GridCurveView, generate_ore_exposure_paths,
)
from ingot.adapters.scenario_inputs.ore_exposure_sim_market_grid import resolve_ore_exposure_sim_market_grid
from ingot.adapters.source_binding import bind_source_file
from ingot.errors import UnsupportedInputError
from ingot.market.native_recipes import _ql_curve
from ingot.scenario_identity import canonical_day_counter
from ingot.simulation.cross_asset_equity import EquityLgmFactor


EQUITY_KINDS = frozenset({ExposureTradeKind.EQUITY_FORWARD, ExposureTradeKind.EQUITY_OPTION})


def _equity_market(assembly, model):
    selected = {"entrypoint": assembly.entrypoint, **assembly.source_files}
    selected["simulation"] = selected.pop("simulationFile")
    files = {key: bind_source_file(path, key) for key, path in selected.items()}
    for key, file in files.items():
        expected = (assembly.simulation_source.source_sha256 if key == "simulation"
                    else assembly.source_sha256["oreXml" if key == "entrypoint" else key])
        if file.sha256 != expected:
            raise UnsupportedInputError(f"source equity market binding changed: {key}")
    root = ET.fromstring(files["entrypoint"].contents)
    subset = ET.Element("Portfolio")
    for trade in source_portfolio_root(assembly):
        if trade.findtext("TradeType") in {"EquityForward", "EquityOption"}:
            subset.append(trade)
    trades = _portfolio(subset, assembly.asof, model.currency)
    if {trade.contract.underlying_id for trade in trades} != {model.name}:
        raise UnsupportedInputError("native equity model name differs from the portfolio underlying")
    for product, convention, engine in (
        ("EquityForward", "DiscountedCashflows", "DiscountingEquityForwardEngine"),
        ("EquityOption", "BlackScholesMerton", "AnalyticEuropeanEngine"),
    ):
        if any(trade.trade_type == product for trade in trades):
            require_exposure_engine(assembly, product, convention, engine)
    provenance = sha256(repr(tuple((key, item.sha256) for key, item in files.items())).encode()).hexdigest()
    source = EquityLinearSource(root, MappingProxyType(files), assembly.asof, model.currency,
                                model.name, trades, MappingProxyType({}), (), 0.0, provenance)
    return read_equity_linear_market(source, dynamics=True)


def _scenario_equity_configuration(raw, equity):
    node = ET.fromstring(raw).find("./Market")
    if node is None:
        raise UnsupportedInputError("mixed equity requires a simulation market")
    _fields(node, {"BaseCurrency", "Currencies", "BenchmarkCurves", "YieldCurves",
                   "Equities", "EquityVolatilities", "FxVolatilities",
                   "AggregationScenarioDataCurrencies"})
    equities = node.find("Equities")
    vol = node.find("EquityVolatilities")
    curves = node.find("BenchmarkCurves")
    if equities is None or vol is None or curves is None:
        raise UnsupportedInputError("native equity scenario model needs explicit spot, volatility and carry roles")
    _fields(equities, {"Names", "SimulateDividendYield", "DividendTenors"})
    _fields(vol, {"Names", "Simulate", "ReactionToTimeDecay", "Expiries"})
    _fields(curves, {"BenchmarkCurve"})
    benchmark = curves.find("BenchmarkCurve")
    _fields(benchmark, {"Name", "Currency"})
    _text_fields(benchmark, {"Name", "Currency"})
    for block, flag in ((equities, "SimulateDividendYield"), (vol, "Simulate")):
        _text_fields(block, set(item.tag for item in block) - {"Names"})
        names = block.find("Names")
        _fields(names, {"Name"})
        _text_fields(names, {"Name"})
        if names.findtext("Name") != equity.source.name or block.findtext(flag) != "false":
            raise UnsupportedInputError("mixed equity supports one name, deterministic dividend and static volatility")
    if (vol.findtext("ReactionToTimeDecay") != "ForwardVariance"
            or benchmark.findtext("Currency") != equity.source.currency
            or benchmark.findtext("Name") != equity.forecast_curve.curve_id):
        raise UnsupportedInputError("mixed equity requires the selected benchmark and forward-variance clock")


def build_fixed_equity_exposure_source(entrypoint, assembly):
    """Read the unchanged source, build one joint path book and its named equity curves."""
    selection = partition_exposure_portfolio(assembly)
    if (not selection.kinds & EQUITY_KINDS
            or selection.kinds - EQUITY_KINDS - {ExposureTradeKind.FIXED_SWAP, ExposureTradeKind.FX_FORWARD}):
        raise UnsupportedInputError("mixed equity XVA supports European equity options, forwards and fixed/fixed swaps")
    load_exposure_fixings(assembly)
    raw = assembly.source_files["simulationFile"].read_bytes()
    extension = resolve_fixed_equity_extension(raw)
    source = load_ore_exposure_model(entrypoint, fixed_equity=True)
    equity = _equity_market(assembly, extension)
    _scenario_equity_configuration(raw, equity)
    if (source.closeout_grid is not None or source.forward_references
            or canonical_day_counter(source.grid.model_clock) != "ACT/365F"
            or len(source.model.cross_asset.currencies) != 2
            or extension.currency == source.model.cross_asset.domestic_currency
            or set(source.model_discount_references) != set(source.scenario_discount_references)):
        raise UnsupportedInputError("mixed equity requires nonbase underlying and matching fixed A365F LGM roles")
    if not isclose(extension.sigma, equity.vol, rel_tol=0.0, abs_tol=1e-15):
        raise UnsupportedInputError("mixed equity requires equal model sigma and flat market pricing volatility")

    simulation = assembly.roles["simulation"]
    discounts = dict(source.scenario_discount_references)
    for name in ("pricing", "lgmcalibration", "fxcalibration", "simulation", "eqcalibration"):
        role = assembly.roles.get(name)
        if role is None or role.selector.requested_configuration != role.selector.selected_configuration:
            raise UnsupportedInputError(f"mixed equity lacks an explicit {name} market configuration")
        actual = role.selector.objects["DiscountingCurves"].values
        if any(actual.get(currency) != ref for currency, ref in discounts.items()):
            raise UnsupportedInputError("mixed equity requires identical original model/payment-curve roles")
    for binding in source.fx_spot_bindings:
        convention = resolve_fx_spot_convention(
            assembly.source_files["conventionsFile"], (binding.model_pair[:3], binding.model_pair[3:]))
        if convention.spot_days != 0:
            raise UnsupportedInputError("mixed equity prototype requires same-day native FX spot settlement")
        if assembly.roles["pricing"].fx_spots != simulation.fx_spots:
            raise UnsupportedInputError("mixed equity requires matching source pricing and simulation FX spots")
    references = set(discounts.values())
    spot_refs = {binding.source_reference for binding in source.fx_spot_bindings}
    hashes = dict(assembly.source_sha256)
    hashes["simulationFile"] = assembly.simulation_source.source_sha256
    selected = OreExposureScenarioMarket(
        asof=assembly.asof,
        discount_curves={ref: assembly.available_curves[ref] for ref in references},
        forward_curves={},
        fx_spots={ref: assembly.available_fx_spots[ref] for ref in spot_refs},
        role_configurations={name: role.selector.selected_configuration for name, role in assembly.roles.items()},
        object_provenance={ref: f"equity-xva:{equity.source.provenance}:{ref}" for ref in references | spot_refs},
        source_sha256=hashes,
        scenario_curve_grid=resolve_ore_exposure_sim_market_grid(
            raw, expected_sha256=assembly.simulation_source.source_sha256),
    )
    currency = extension.currency
    forecast_ref = f"Yield/{currency}/{equity.forecast_curve.curve_id}"
    forecast = _GridCurveView(
        forecast_ref, _ql_curve(equity.forecast_curve), source, equity.source.provenance)
    dividend = _GridCurveView(
        equity.dividend_curve.curve_id, _ql_curve(equity.dividend_curve), source, equity.source.provenance)
    axis = EquityLgmFactor(extension.name, currency, equity.spot, extension.sigma,
                          forecast, dividend, extension.correlation)
    generated = generate_ore_exposure_paths(source, selected, equity=axis)
    market = build_ore_lgm_scenario_market(source, selected, generated)
    return (ExposureLinearCalibratedRun(assembly, extension.projection, ExposureCCSLgmRun(generated, market)),
            equity, forecast, dividend)
