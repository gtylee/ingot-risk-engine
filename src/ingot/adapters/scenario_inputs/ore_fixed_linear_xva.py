"""Replay the raw ORE source for fixed-model linear bilateral XVA.

Scope: local term IRS and deliverable FX forwards, fixed LGM/FX coefficients,
common selected role curves, no collateral or stochastic credit. The raw
source is independently valued; native ORE observations are not inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np

from ingot.adapters.ore_exposure_source import resolve_exposure_source_files
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.scenario_inputs.ore_exposure_model import load_ore_exposure_model
from ingot.adapters.scenario_inputs.ore_exposure_paths import OreExposureGeneratedPaths
from ingot.adapters.scenario_inputs.ore_fixed_linear_market import build_fixed_linear_market, OreLinearSettlementMarket
from ingot.adapters.scenario_inputs.ore_mpor_credit import _source_hazard_curve
from ingot.conventions.registry import IndexConventionRegistry
from ingot.domain import FXForward, Swap
from ingot.errors import UnsupportedInputError
from ingot.exposure import CreditInputs, DiscountedMarkCube, NettingAssignments, TradeMarkCube, aggregate_exposures, compute_cva_dva
from ingot.exposure.kernels import DeflatedExposureProfiles, XvaResult
from ingot.exposure.array_storage import NativeStoredFloat32Array
from ingot.market.contracts import compile_cashflow_specs
from ingot.scenario_pricing.lgm_swap_paths import build_lgm_swap_path_bindings, price_lgm_swap_path_marks
from ingot.scenario_pricing.lgm_fx import price_lgm_fx_forward


@dataclass(frozen=True, slots=True)
class OreFixedLinearXvaResult:
    """Independent generated state, raw and native-storage deflated marks and XVA."""
    generated: OreExposureGeneratedPaths
    pricing_market: OreLinearSettlementMarket
    raw_cube: TradeMarkCube
    stored_cube: DiscountedMarkCube
    assignments: NettingAssignments
    profiles: Mapping[str, DeflatedExposureProfiles]
    xva: Mapping[str, XvaResult]
    source_sha256: Mapping[str, str]

    def __post_init__(self):
        for field in ("profiles", "xva", "source_sha256"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))


def _inactive_netting_sets(raw: bytes, portfolio) -> dict[str, str]:
    root = ET.fromstring(raw)
    if root.tag != "NettingSetDefinitions":
        raise UnsupportedInputError("fixed-linear XVA requires explicit CSA definitions")
    inactive = {}
    for node in root.findall("NettingSet"):
        ids, flags = node.findall("NettingSetId"), node.findall("ActiveCSAFlag")
        name = ids[0].text.strip() if len(ids) == 1 and ids[0].text else ""
        flag = flags[0].text.strip().casefold() if len(flags) == 1 and flags[0].text else ""
        if not name or name in inactive or flag not in {"false", "true"}:
            raise UnsupportedInputError("fixed-linear XVA has invalid netting definitions")
        inactive[name] = flag == "false"
    counterparties = {}
    for trade in portfolio:
        net = trade.netting_set
        if not net or not trade.counterparty or not inactive.get(net):
            raise UnsupportedInputError("fixed-linear XVA requires explicit inactive CSA on every trade")
        if counterparties.setdefault(net, trade.counterparty) != trade.counterparty:
            raise UnsupportedInputError("one counterparty is required per legal netting set")
    return counterparties


def _credit_profiles(source, files, hashes, counterparts, own, dates, clock):
    role = source.market_roles["pricing"]
    curves = role.objects["DefaultCurves"]
    names = set(counterparts.values()) | {own}
    if not own or own in counterparts.values() or not names <= curves.values.keys():
        raise UnsupportedInputError("fixed-linear XVA requires explicit selected own and counterparty hazard curves")
    text = {}
    for key in ("curveConfigFile", "conventionsFile", "marketDataFile"):
        raw = files[key].read_bytes()
        if sha256(raw).hexdigest() != hashes[key]:
            raise UnsupportedInputError(f"fixed-linear XVA credit source changed: {key}")
        text[key] = raw.decode()
    selected = {name: _source_hazard_curve(curve_config_text=text["curveConfigFile"],
        conventions_text=text["conventionsFile"], market_text=text["marketDataFile"], asof=source.asof,
        curve_reference=curves.values[name], role_configuration=role.selected_configuration,
        role_source_id=curves.source_ids[name]) for name in names}
    return {net: CreditInputs(dates, tuple(selected[cp].survival(d) for d in dates),
        tuple(selected[own].survival(d) for d in dates), selected[cp].recovery, selected[own].recovery,
        clock, f"source hazards:{selected[cp].source_digest}:{selected[own].source_digest}")
        for net, cp in counterparts.items()}


def run_fixed_linear_ore_xva(entrypoint: str | Path, *, quantile: float = .95) -> OreFixedLinearXvaResult:
    """Execute the scoped raw ORE entrypoint, returning the independent run.

    Does not publish ORE's full CLI report suite. Unsupported source economics
    fail closed; the typed native exact-fixing lane is unchanged.
    """
    path = Path(entrypoint)
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError("fixed-linear XVA requires a regular ORE entrypoint")
    path = path.resolve()
    entry_bytes = path.read_bytes()
    root = ET.fromstring(entry_bytes)
    reports = read_ore_report_request(root)
    active = reports.active_by_name
    if not {"npv", "simulation", "xva"} <= active.keys() or set(active) - {"npv", "cashflow", "simulation", "xva"}:
        raise UnsupportedInputError("fixed-linear XVA requires only NPV, simulation, XVA and optional cashflow analytics")
    simulation_parameters = {"active", "simulationConfigFile", "pricingEnginesFile", "baseCurrency",
                             "cubeFile", "aggregationScenarioDataFileName", "scenariodump"}
    if set(active["simulation"].parameters) - simulation_parameters:
        raise UnsupportedInputError("fixed-linear XVA has unsupported simulation analytic parameters")
    xva = active["xva"]
    if (xva.parameter("cva", "N") != "Y" or xva.parameter("dva", "N") != "Y"
            or xva.parameter("useXvaRunner", "N") != "N"):
        raise UnsupportedInputError("fixed-linear XVA supports the original bilateral CVA/DVA analytic")
    allowed = {"active", "cva", "dva", "dvaName", "useXvaRunner", "csaFile", "cubeFile", "scenarioFile",
               "baseCurrency", "exposureProfiles", "exposureProfilesByTrade", "rawCubeOutputFile", "netCubeOutputFile"}
    if set(xva.parameters) - allowed:
        raise UnsupportedInputError("fixed-linear XVA has unsupported XVA analytic parameters")
    asof, paths, simulation = resolve_exposure_source_files(path, root, reports)
    simulation.require_supported_rates_fx_path_model()
    files = {**paths, "oreXml": path}
    hashes = {name: sha256(obj.read_bytes()).hexdigest() for name, obj in files.items()}
    if hashes["oreXml"] != sha256(entry_bytes).hexdigest() or hashes["simulationFile"] != simulation.source_sha256:
        raise UnsupportedInputError("fixed-linear XVA source changed during resolution")
    request = read_request(path, analytic_scope=frozenset({"npv"}))
    if asof != request.context.asof:
        raise UnsupportedInputError("fixed-linear XVA source asof differs")
    if any(not isinstance(t, (Swap, FXForward)) or (isinstance(t, Swap) and
            len({leg.currency for leg in t.legs}) != 1) for t in request.portfolio):
        raise UnsupportedInputError("fixed-linear XVA supports only local term swaps and FX forwards")
    if any(a.parameter("baseCurrency") not in {None, "", request.context.base_currency}
           for a in (active["simulation"], xva)):
        raise UnsupportedInputError("fixed-linear XVA source reporting currencies differ")
    csa_name = xva.parameter("csaFile")
    if not csa_name or Path(csa_name).name != csa_name:
        raise UnsupportedInputError("fixed-linear XVA requires one explicit local CSA file")
    csa = request.input_dir / csa_name
    if csa.is_symlink() or not csa.is_file():
        raise UnsupportedInputError("fixed-linear XVA requires a regular CSA file")
    csa_bytes = csa.read_bytes()
    files["csaFile"] = csa
    hashes["csaFile"] = sha256(csa_bytes).hexdigest()
    counterparts = _inactive_netting_sets(csa_bytes, request.portfolio)
    model = load_ore_exposure_model(path)
    snapshot = load_market_snapshot(request)
    model_hashes = dict(model.source_sha256)
    if any(model_hashes.get(key) != hashes[raw_key] for key, raw_key in (
            ("ore_xml", "oreXml"), ("simulation_xml", "simulationFile"), ("market_config_xml", "marketConfigFile"))):
        raise UnsupportedInputError("fixed-linear XVA model source changed during resolution")
    if any(snapshot.source_sha256.get(key) != hashes[raw_key] for key, raw_key in (
            ("curve_config_file", "curveConfigFile"), ("market_config_file", "marketConfigFile"),
            ("conventions_file", "conventionsFile"), ("market_data_file", "marketDataFile"),
            ("fixing_data_file", "fixingDataFile"))):
        raise UnsupportedInputError("fixed-linear XVA market source changed during resolution")
    built = build_source_bound_market(request, snapshot)
    generated, market = build_fixed_linear_market(model, snapshot, built,
        simulation_bytes=paths["simulationFile"].read_bytes(), source_hashes=hashes)
    flows = compile_cashflow_specs(request, index_overrides=snapshot.index_overrides)
    registry = IndexConventionRegistry(snapshot.index_overrides)
    indices = {f.index: registry.make(f.index) for f in flows if f.index and f.pay_date > asof}
    trades = {trade.trade_id: trade for trade in request.portfolio}
    leg_days = {(f.trade_id, f.leg_no): (leg.fixing_days if leg.fixing_days_explicit else indices[f.index].fixingDays())
                for f in flows if f.index and f.pay_date > asof
                for leg in (trades[f.trade_id].legs[f.leg_no],)}
    if any(f.fixing_date == asof and f.pay_date > asof and f.index and
            (f.index, asof) not in snapshot.fixings for f in flows):
        raise UnsupportedInputError("fixed-linear XVA requires an observed fixing on asof")
    marks = {}
    if flows:
        bindings = build_lgm_swap_path_bindings(flows, market, ibor_indices=indices,
            fixing_days_by_leg=leg_days, observed_fixings=snapshot.fixings,
            use_at_par_coupons=request.use_at_par_coupons_trades)
        marks.update(price_lgm_swap_path_marks(bindings).marks)
    for trade in request.portfolio:
        if isinstance(trade, FXForward):
            marks[trade.trade_id] = price_lgm_fx_forward(trade, request.fx_settlement_dates[trade.trade_id], market)
    ids = tuple(trades)
    dates = generated.scenarios.grid.calendar_dates
    identity = generated.scenarios.identity
    currency = identity.measure_currency
    if set(marks) != set(ids):
        raise UnsupportedInputError("fixed-linear XVA requires one mark for every source trade")
    raw = np.stack([marks[trade].T for trade in ids])
    stored = (raw / generated.scenarios.numeraires[currency].T).astype(np.float32)
    raw_cube = TradeMarkCube(ids, dates, raw, currency, identity.day_counter, identity.path_ids, identity)
    stored_cube = DiscountedMarkCube(ids, dates, NativeStoredFloat32Array.from_values(stored,
        stored.shape, name="fixed-linear ORE stored marks"), currency, identity.day_counter, identity.path_ids, identity)
    assignments = NettingAssignments(ids, tuple(trades[trade].netting_set for trade in ids))
    profiles = aggregate_exposures(stored_cube, assignments, quantile=quantile)
    credits = _credit_profiles(model, files, hashes, counterparts, xva.parameter("dvaName"), dates, identity.day_counter)
    adjustments = {net: compute_cva_dva(profile, credits[net]) for net, profile in profiles.items()}
    if any(sha256(obj.read_bytes()).hexdigest() != hashes[name] for name, obj in files.items()):
        raise UnsupportedInputError("fixed-linear XVA source changed during valuation")
    return OreFixedLinearXvaResult(generated, market, raw_cube, stored_cube, assignments, profiles, adjustments, hashes)


__all__ = ["OreFixedLinearXvaResult", "run_fixed_linear_ore_xva"]
