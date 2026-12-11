"""Original ORE predecessor/consumer CLI calculations with source-owned reports."""
from __future__ import annotations

from dataclasses import replace
import gzip
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.report_inputs.exposure_lgm_simulation_reports import _aggregation_values, _generator_xml
from ingot.adapters.report_inputs.original_curves import inspect_original_curves_report, render_original_curve_diagnostics
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.scenario_inputs.ore_mpor_cli_source import (
    resolve_mpor_cli_pair, verify_mpor_predecessor_receipt, _params,
)
from ingot.adapters.scenario_inputs.ore_mpor_predecessor import build_ore_mpor_predecessor_run
from ingot.adapters.scenario_inputs.ore_mpor_swaps import build_ore_mpor_predecessor_cubes
from ingot.adapters.product_inputs.ore_term_swaps import compile_ore_term_swap_portfolio
from ingot.adapters.scenario_inputs.ore_mpor_stored_flows import stored_swap_flows
from ingot.adapters.scenario_inputs.ore_mpor_ordinary import render_mpor_ordinary_reports
from ingot.adapters.scenario_inputs.ore_mpor_native_xva import render_mpor_native_xva
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import NettingAssignments
from ingot.reports.minimal_setup_simulation import render_aggregation_scenario_data_report
from ingot.reports.ore_cube_flows import render_ore_cube_with_flows, render_ore_cube_flow_reports
from ingot.reports.publication import report_filename
from ingot.scenario_pricing.lgm_swap_paths import build_lgm_swap_path_bindings


def _artifact(name,analytic,files=(),*,status='COMPLETE',blockers=(),requested=True,**metadata):
    return dict(name=name,analytic=analytic,requested=requested,status=status,output_files=tuple(files),
                row_count=None,blockers=tuple(blockers),**metadata)


def _filename(value,default):
    selected=value or default
    if not report_filename(selected):raise UnsupportedInputError('invalid source report filename')
    return selected


def _selected_csa(source: Path, params, netting_sets):
    filename=_filename(params.get('csaFile'),'')
    path=source.parent/filename
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError('MPOR selected CSA source must be a regular file')
    raw=path.read_bytes(); root=ET.fromstring(raw)
    if root.tag!='NettingSetDefinitions':raise UnsupportedInputError('MPOR selected CSA root is invalid')
    active={}
    for net in netting_sets:
        nodes=[node for node in root.findall('./NettingSet') if node.findtext('NettingSetId')==net]
        if len(nodes)!=1:raise UnsupportedInputError('MPOR used netting set lacks source CSA')
        flag=(nodes[0].findtext('ActiveCSAFlag') or '').strip().casefold()
        if flag not in ('true','false'):raise UnsupportedInputError('unresolved selected CSA flag')
        active[net]=flag=='true'
    return path,sha256(raw).hexdigest(),active


def build_mpor_cli_artifacts(source: Path, *, manifest_name: str):
    """Run native-shaped producer/consumer reports on the matched raw source pair.

    Producer publishes a depth-three stored flow cube and aggregation data
    with complete source lineage in the ordinary transactional receipt.
    Consumer first verifies the exact predecessor files and regenerates the
    same source values independently to bind the receipt to current raw inputs
    (no trusting arbitrary or mutable persisted numerical arrays). Its report
    uses that proven predecessor identity and actual active CSA calculations.
    """
    pair=resolve_mpor_cli_pair(source)
    receipt=None if pair.is_producer else verify_mpor_predecessor_receipt(pair, manifest_name=manifest_name)
    root=ET.parse(source).getroot(); request=read_ore_report_request(root)
    active=request.active_by_name; lineage=pair.request.source_lineage
    expected={'npv','cashflow','curves','xva'} | ({'simulation'} if pair.is_producer else set())
    if set(active)!=expected:
        raise UnsupportedInputError('MPOR scoped source selects unsupported analytics')
    run=build_ore_mpor_predecessor_run(pair.consumer,pair.producer,max_fx_sigma=.5)
    cubes=build_ore_mpor_predecessor_cubes(run)
    if receipt is not None and (receipt['lineage_sha256']!=cubes.lineage.artifact_sha256
            or receipt['source_sha256']!=dict(cubes.source_sha256)):
        raise UnsupportedInputError('MPOR predecessor source or numerical lineage changed; run producer again')
    portfolio=compile_ore_term_swap_portfolio(run.source_files['portfolioFile'],run.source_files['fixingDataFile'],run.source.asof,
        conventions_file=run.source_files["conventionsFile"],
        ignore_source_break_actions=True)
    order=sorted(range(len(cubes.grid_deflated.trade_ids)),key=lambda i:cubes.grid_deflated.trade_ids[i])
    ids=tuple(cubes.grid_deflated.trade_ids[i] for i in order)
    stored=replace(cubes.grid_deflated,trade_ids=ids,
                   values=np.asarray(cubes.grid_deflated.values,dtype=np.float32)[order])
    assignments=NettingAssignments(ids,tuple(dict(cubes.assignments)[name] for name in ids))
    bindings=build_lgm_swap_path_bindings(portfolio.cashflows,run.pricing_market,
        ibor_indices=portfolio.ibor_indices,fixing_days_by_leg=portfolio.fixing_days_by_leg,
        observed_fixings=portfolio.observed_fixings)
    flows=stored_swap_flows(bindings,ids)
    raw=run.source_files['simulationFile'].read_bytes()
    if dict(run.generated.source_sha256).get('simulation_xml')!=sha256(raw).hexdigest():
        raise UnsupportedInputError('source MPOR scenario configuration changed')
    sim_xml=_generator_xml(raw,run.source.model.process)
    cube_data=gzip.compress(render_ore_cube_with_flows(stored,flows,scenario_generator_xml=sim_xml).encode(),
                            compresslevel=1,mtime=0)
    scenario=render_aggregation_scenario_data_report(_aggregation_values(
        run.pricing_market, raw, cubes.grid_deflated.dates[1:]))
    sim_outputs={lineage.producer_cube_file:cube_data,lineage.producer_scenario_file:scenario}
    if receipt is not None:
        if {name:sha256(value).hexdigest() for name,value in sim_outputs.items()}!=receipt['required_hashes']:
            raise UnsupportedInputError('MPOR regenerated predecessor bytes differ from committed outputs')
        # Recheck after calculation in case another process changed the receipt.
        if verify_mpor_predecessor_receipt(pair, manifest_name=manifest_name)!=receipt:
            raise UnsupportedInputError('MPOR predecessor generation changed during consumer execution')
    reports={}; artifacts=[]
    def publish(name,analytic,values,**meta):
        if set(reports)&set(values):raise UnsupportedInputError('source MPOR report names collide')
        reports.update(values);artifacts.append(_artifact(name,analytic,tuple(values),**meta))
    if pair.is_producer:
        publish('predecessor_source_identity','simulation',sim_outputs,
                lineage_sha256=cubes.lineage.artifact_sha256,source_sha256=dict(cubes.source_sha256),
                consumer_sha256=sha256(pair.consumer.read_bytes()).hexdigest(),
                factor_order=run.source_factor_order, samples=len(stored.path_ids),
                grid_dates=tuple(day.isoformat() for day in stored.dates))
    else:
        artifacts.append(_artifact('verified_predecessor_generation','xva',(),requested=False,
            generation_id=receipt['generation_id'],receipt_sha256=receipt['receipt_sha256'],
            lineage_sha256=receipt['lineage_sha256']))
    ordinary=render_mpor_ordinary_reports(run,portfolio,npv_filename=_filename(active['npv'].parameter('outputFileName'),'npv.csv'),
                                           flow_filename=_filename(active['cashflow'].parameter('outputFileName'),'flows.csv'))
    for analytic,name in (('npv',next(iter(ordinary))),('cashflow',next(reversed(ordinary)))):
        publish(analytic,analytic,{name:ordinary[name]})
    assembly=assemble_exposure_market(pair.producer)
    # Explicit source roles already bound by raw calibration. Curve output is
    # the configured same common request; the full inflation/calibration
    # companions are still not fabricated from a partial market.
    coverage=inspect_original_curves_report(assembly)
    diagnostics=render_original_curve_diagnostics(coverage)
    if diagnostics:
        publish('curves_diagnostic','curves',dict(diagnostics),requested=False)
    artifacts.append(_artifact('curves','curves',(),status='UNSUPPORTED',
       blockers=('full configured curve and market calibration companions remain outside the supported report scope',)))
    params=_params(root,'xva')
    csa_path,csa_digest,flags=_selected_csa(source,params,set(assignments.netting_sets))
    if pair.is_producer and any(flags.values()):
        raise UnsupportedInputError('scoped MPOR predecessor producer requires inactive CSA')
    if not pair.is_producer and not all(flags.values()):
        raise UnsupportedInputError('scoped MPOR consumer requires active CSA for each used netting set')
    xva,net=render_mpor_native_xva(run,cubes,stored,assignments,portfolio,assembly,
                                  params=params,active_csa=flags)
    raw_cube,net_cube=render_ore_cube_flow_reports(stored,assignments,flows,netting_values=net)
    raw_name = _filename(params.get('rawCubeOutputFile'),'rawcube.csv')
    net_name = _filename(params.get('netCubeOutputFile'),'netcube.csv')
    report_names = tuple(xva) + (raw_name,net_name)
    if len({name.casefold() for name in report_names}) != len(report_names):
        raise UnsupportedInputError('source XVA output filenames collide')
    xva.update({raw_name:raw_cube,net_name:net_cube})
    if sha256(csa_path.read_bytes()).hexdigest()!=csa_digest:
        raise UnsupportedInputError('selected MPOR CSA changed during report calculation')
    publish('source_symmetric_collateral_static_credit','xva',xva,selected_csa_sha256=csa_digest,
            computed_adjustments=('CVA','DVA','FBA','FCA','FBAexOwnSP','FCAexOwnSP','FBAexAllSP',
                                  'FCAexAllSP','COLVA','CollateralFloor','AllocatedCVA','AllocatedDVA'))
    run.assert_sources_unchanged();assembly.assert_sources_unchanged()
    return reports,tuple(artifacts),tuple(active)
