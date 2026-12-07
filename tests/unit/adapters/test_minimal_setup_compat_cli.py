import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.cli import main
from ingot import cli as cli_module
from ingot.adapters import minimal_setup_original_cli as original_cli
from ingot.adapters.minimal_setup_request_files import UnsupportedMinimalSetupRequest
from ingot.engine import (
    EngineCapabilityDispatch, EngineCapabilityStatus, dispatch_ore_capability,
)
from ingot.validation.fast.ore_simulation_artifacts import read_ore_npv_cube


NATIVE=Path('/Users/gordonlee/Documents/Engine/Examples/MinimalSetup/Input')
PINNED=Path('/private/tmp/pythonore-e2dff507c/Examples/MinimalSetup/Input')
_SOURCE_FILES=("ore.xml","simulation.xml","curveconfig.xml","conventions.xml",
               "todaysmarket.xml","market_20160205_flat.txt","fixings_20160205.txt",
               "netting.xml","portfolio_swap.xml","pricingengine.xml")


def _relocated_case(tmp_path, *, aliases=False, selector='libor', disabled=False,
                   sample_count=None, future_engine=False, custom_outputs=False,
                   reformat_simulation=False, reformat_source_xml=False,
                   alternate_market=None, disable_market_calibration=False):
    examples=tmp_path/'moved-root'/'Examples'
    case=examples/'MinimalSetup'
    input_dir=case/'Input'
    shared=examples/'Input'
    input_dir.mkdir(parents=True)
    shared.mkdir(parents=True)
    for name in _SOURCE_FILES:
        shutil.copyfile(NATIVE/name,input_dir/name)
    shared_engine=Path('/Users/gordonlee/Documents/Engine/Examples/Input/pricingengine.xml')
    shutil.copyfile(shared_engine,shared/'pricingengine.xml')
    ore=ET.parse(input_dir/'ore.xml').getroot()
    if aliases:
        rename={
            'curveConfigFile':('curveconfig.xml','curves-alt.xml'),
            'conventionsFile':('conventions.xml','conventions-alt.xml'),
            'marketConfigFile':('todaysmarket.xml','market-alt.xml'),
            'marketDataFile':('market_20160205_flat.txt','quotes-alt.txt'),
            'fixingDataFile':('fixings_20160205.txt','fixings-alt.txt'),
            'portfolioFile':('portfolio_swap.xml','portfolio-alt.xml'),
            'pricingEnginesFile':('pricingengine.xml','trade-engine-alt.xml'),
        }
        for param,(old,new) in rename.items():
            shutil.copyfile(input_dir/old,input_dir/new)
            ore.find(f"./Setup/Parameter[@name='{param}']").text=new
        shutil.copyfile(input_dir/'simulation.xml',input_dir/'simulation-alt.xml')
        simulation=ore.find("./Analytics/Analytic[@type='simulation']")
        simulation.find("./Parameter[@name='simulationConfigFile']").text='simulation-alt.xml'
        shutil.copyfile(shared_engine,shared/'simulation-engine-alt.xml')
        simulation.find("./Parameter[@name='pricingEnginesFile']").text='../../Input/simulation-engine-alt.xml'
        shutil.copyfile(input_dir/'netting.xml',input_dir/'csa-alt.xml')
        ore.find("./Analytics/Analytic[@type='xva']/Parameter[@name='csaFile']").text='csa-alt.xml'
    if alternate_market is not None:
        market_path=input_dir/('market-alt.xml' if aliases else 'todaysmarket.xml')
        market=ET.parse(market_path).getroot()
        for node in list(market):
            if node.get('id')!='default':
                continue
            alias=deepcopy(node)
            alias.set('id','alternate')
            if alias.tag=='Configuration':
                for child in alias:
                    child.text='alternate'
            elif alternate_market=='different' and alias.tag=='DiscountingCurves':
                alias.find("./DiscountingCurve[@currency='EUR']").text='Yield/EUR/EUR6M'
            market.append(alias)
        market_path.write_bytes(ET.tostring(market,encoding='utf-8',xml_declaration=True))
    for node in ore.findall('./Markets/Parameter'):
        node.text=selector
    if disabled:
        ore.find("./Analytics/Analytic[@type='simulation']/Parameter[@name='active']").text='N'
        ore.find("./Analytics/Analytic[@type='xva']/Parameter[@name='active']").text='N'
    if disable_market_calibration:
        curves=ore.find("./Analytics/Analytic[@type='curves']")
        ET.SubElement(curves,'Parameter',{'name':'outputTodaysMarketCalibration'}).text='N'
    if custom_outputs:
        names={
            ('npv','outputFileName'):'npv-custom.csv',
            ('cashflow','outputFileName'):'flows-custom.csv',
            ('curves','outputFileName'):'curves-custom.csv',
            ('simulation','cubeFile'):'cube-custom.csv.gz',
            ('simulation','aggregationScenarioDataFileName'):'scenarios-custom.csv.gz',
            ('xva','rawCubeOutputFile'):'rawcube-custom.csv',
            ('xva','netCubeOutputFile'):'netcube-custom.csv',
        }
        for (kind,param),value in names.items():
            node=ore.find(f"./Analytics/Analytic[@type='{kind}']/Parameter[@name='{param}']")
            node.text=value
        ore.find("./Analytics/Analytic[@type='xva']/Parameter[@name='cubeFile']").text='cube-custom.csv.gz'
        ore.find("./Analytics/Analytic[@type='xva']/Parameter[@name='scenarioFile']").text='scenarios-custom.csv.gz'
    (input_dir/'ore.xml').write_bytes(ET.tostring(ore,encoding='utf-8',xml_declaration=True))
    if sample_count is not None:
        sim=ET.parse(input_dir/'simulation.xml').getroot()
        sim.find('./Parameters/Samples').text=str(sample_count)
        (input_dir/'simulation.xml').write_bytes(ET.tostring(sim,encoding='utf-8',xml_declaration=True))
    if future_engine:
        engine=ET.parse(shared/'pricingengine.xml').getroot()
        engine.find("./Product[@type='Swap']/Engine").text='FUTURE_ENGINE'
        (shared/'pricingengine.xml').write_bytes(ET.tostring(engine,encoding='utf-8',xml_declaration=True))
    if reformat_simulation:
        simulation_ref=ore.findtext(
            "./Analytics/Analytic[@type='simulation']/Parameter[@name='simulationConfigFile']")
        simulation_path=input_dir/simulation_ref
        simulation=ET.parse(simulation_path).getroot()
        ET.indent(simulation,space='  ')
        simulation_path.write_bytes(ET.tostring(simulation,encoding='utf-8',xml_declaration=True))
    if reformat_source_xml:
        for path in (*input_dir.glob('*.xml'),*shared.glob('*.xml')):
            tree=ET.parse(path)
            ET.indent(tree,space='  ')
            path.write_bytes(ET.tostring(tree.getroot(),encoding='utf-8',xml_declaration=True))
        market_path=input_dir/('quotes-alt.txt' if aliases else 'market_20160205_flat.txt')
        market_path.write_bytes(market_path.read_bytes()+b'\n# formatting-only quote source change\n')
    return case,input_dir


def test_explicit_original_1000_path_cli_writes_labelled_computed_reports(tmp_path):
    output=tmp_path/'diagnostics'
    status=main([str(NATIVE/'ore.xml'),'--minimal-setup-compatibility',
                 '--pinned-input',str(PINNED),'--diagnostic-output',str(output)])
    assert status==0
    assert {p.name for p in output.iterdir()}=={
        'npv.csv','flows.csv','curves.csv','ingot_compatibility_cube.csv',
        'ingot_compatibility_exposure.csv','ingot_compatibility_manifest.json'}
    manifest=json.loads((output/'ingot_compatibility_manifest.json').read_text())
    assert manifest['path_count']==1000
    assert manifest['observation_count']==81
    assert manifest['process_clock']=='ACT/ACT-ISDA'
    assert manifest['source_curve_clock']=='ACT/360'
    assert manifest['cube_unit']=='EUR/numeraire'
    assert manifest['native_ore_executable_run'] is False
    assert [x[0] for x in manifest['blocked_analytics']]==['simulation','xva']
    with (output/'ingot_compatibility_cube.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==81001
    assert rows[0]['Sample']=='0' and rows[0]['Date']=='2016-02-05'
    assert rows[1]['Sample']=='1' and rows[1]['Date']=='2016-08-05'
    assert rows[-1]['Sample']=='1000' and rows[-1]['Date']=='2056-08-07'
    assert all(row['ValueUnit']=='EUR/numeraire' for row in rows[:10])
    with (output/'ingot_compatibility_exposure.csv').open() as stream:
        profiles=list(csv.DictReader(stream))
    assert len(profiles)==82
    assert profiles[0]['Date']=='2016-02-05'


def test_one_argument_original_cli_uses_engine_dispatch_then_fails_full_gate(tmp_path, monkeypatch):
    case, input_dir = _relocated_case(tmp_path)
    monkeypatch.chdir(case)
    calls=[]
    request=original_cli.resolve_minimal_setup_request(
        input_dir/'ore.xml', working_directory=case)
    monkeypatch.setattr(cli_module,"dispatch_ore_capability",lambda path, **kwargs:
        EngineCapabilityDispatch("minimal_setup_joint_eur_gbp_diagnostic",
                                 EngineCapabilityStatus.RESOLVED,request=request))
    monkeypatch.setattr(original_cli,"run_original_minimal_setup_cli",
                        lambda path,request=None: calls.append((path,request)) or {
                            "blocked_analytics":(("simulation","scope"),("xva","scope")),
                            "unavailable_report_details":(("curves:today_market_calibration","scope"),)})
    assert main([str(input_dir/'ore.xml')])==255
    assert calls==[(input_dir/'ore.xml',request)]


def test_ordinary_cli_rejects_incomplete_compatibility_flags(tmp_path):
    assert main([str(NATIVE/'ore.xml'),'--minimal-setup-compatibility'])==255
    assert main([str(NATIVE/'ore.xml'),'--diagnostic-output',str(tmp_path)])==255
    assert not list(tmp_path.iterdir())


def test_minimal_setup_dispatch_uses_resolved_paths_whitespace_and_market_roles(tmp_path,monkeypatch):
    case,input_dir=_relocated_case(tmp_path,aliases=True,selector='default')
    monkeypatch.chdir(case)
    dispatch=dispatch_ore_capability(input_dir/'ore.xml',working_directory=case)
    assert dispatch.status is EngineCapabilityStatus.RESOLVED
    request=dispatch.request
    assert request.simulation_samples==1000
    assert request.files['curveconfig.xml'].name=='curves-alt.xml'
    assert request.files['simulation.xml'].name=='simulation-alt.xml'
    assert request.files['simulation_pricingengine.xml'].name=='simulation-engine-alt.xml'
    assert set(request.selected_markets.values())=={'default'}


def test_resolved_minimal_setup_source_digest_rejects_later_mutation(tmp_path, monkeypatch):
    case, input_dir = _relocated_case(tmp_path, aliases=True)
    monkeypatch.chdir(case)
    request = original_cli.resolve_minimal_setup_request(input_dir / 'ore.xml')
    request.validate_source_files()
    source = request.files['market_20160205_flat.txt']
    source.write_bytes(source.read_bytes() + b'\n# changed after resolution\n')
    with pytest.raises(UnsupportedMinimalSetupRequest,
                       match='source changed after request resolution'):
        request.validate_source_files()


@pytest.mark.parametrize('market_variant,accepted', [('same',True),('different',False)])
def test_market_selector_aliases_must_resolve_to_the_selected_objects(
    tmp_path,monkeypatch,capsys,market_variant,accepted):
    case,input_dir=_relocated_case(
        tmp_path,selector='alternate',alternate_market=market_variant)
    monkeypatch.chdir(case)
    if accepted:
        dispatch=dispatch_ore_capability(input_dir/'ore.xml',working_directory=case)
        assert dispatch.status is EngineCapabilityStatus.RESOLVED
        request=dispatch.request
        assert set(request.selected_markets.values())=={'alternate'}
        assert request.resolved_market_signature
    else:
        dispatch=dispatch_ore_capability(input_dir/'ore.xml',working_directory=case)
        assert dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED
        assert main([str(input_dir/'ore.xml')])==255
        captured=capsys.readouterr()
        assert 'cannot be normalized to the supported libor/default views' in captured.out
        assert captured.err==''
        assert not (case/'Output').exists()


def test_future_engine_and_unsupported_samples_fail_before_output(tmp_path,monkeypatch,capsys):
    case,input_dir=_relocated_case(tmp_path,future_engine=True)
    monkeypatch.chdir(case)
    dispatch=dispatch_ore_capability(input_dir/'ore.xml',working_directory=case)
    assert dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert main([str(input_dir/'ore.xml')])==255
    captured=capsys.readouterr()
    assert 'unsupported Swap pricing engine' in captured.out
    assert captured.err==''
    assert not (case/'Output').exists()

    other,other_input=_relocated_case(tmp_path/'sample-count',sample_count=50)
    monkeypatch.chdir(other)
    dispatch=dispatch_ore_capability(other_input/'ore.xml',working_directory=other)
    assert dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert main([str(other_input/'ore.xml')])==255
    captured=capsys.readouterr()
    assert 'only 1000 paths are supported' in captured.out
    assert captured.err==''
    assert not (other/'Output').exists()


def test_asof_mutation_stays_on_supported_route_and_fails_closed(tmp_path):
    case,input_dir=_relocated_case(tmp_path)
    ore=input_dir/'ore.xml'
    root=ET.parse(ore).getroot()
    root.find("./Setup/Parameter[@name='asofDate']").text='2017-02-06'
    ore.write_bytes(ET.tostring(root,encoding='utf-8',xml_declaration=True))
    dispatch=dispatch_ore_capability(ore,working_directory=case)
    assert dispatch.status is EngineCapabilityStatus.INVALID_SUPPORTED
    assert 'asofDate' in dispatch.error


def test_disabled_simulation_emits_no_simulation_outputs_and_honors_report_names(
    tmp_path,monkeypatch):
    case,input_dir=_relocated_case(tmp_path,aliases=True,selector='default',
                                    disabled=True,custom_outputs=True)
    monkeypatch.chdir(case)
    assert main([str(input_dir/'ore.xml')])==0
    output=case/'Output'
    names={path.name for path in output.iterdir()}
    assert {'npv-custom.csv','flows-custom.csv','curves-custom.csv',
            'todaysmarketcalibration.csv','todaysmarketcalibration_cashflows.csv',
            'ingot_minimal_setup_manifest.json'}<=names
    assert not any(name in names for name in (
        'cube-custom.csv.gz','scenarios-custom.csv.gz','rawcube-custom.csv',
        'netcube-custom.csv','xva.csv','rawcube.csv','netcube.csv'))
    manifest=json.loads((output/'ingot_minimal_setup_manifest.json').read_text())
    assert manifest['ordinary_request_complete'] is True
    assert manifest['computed_market_calibration_reports']==[
        'todaysmarketcalibration.csv','todaysmarketcalibration_cashflows.csv']
    assert manifest['simulation_outputs_emitted']==[]

    no_cal_case,no_cal_input=_relocated_case(
        tmp_path/'no-calibration',disabled=True,disable_market_calibration=True)
    assert "resolved_minimal_setup_source_views" not in original_cli.__dict__
    monkeypatch.chdir(no_cal_case)
    assert main([str(no_cal_input/'ore.xml')])==0
    no_cal_names={path.name for path in (no_cal_case/'Output').iterdir()}
    assert 'todaysmarketcalibration.csv' not in no_cal_names
    assert 'todaysmarketcalibration_cashflows.csv' not in no_cal_names


def test_market_calibration_flag_is_only_read_from_curves_analytic(tmp_path,monkeypatch):
    case,input_dir=_relocated_case(
        tmp_path,disabled=True,disable_market_calibration=True)
    ore=input_dir/'ore.xml'
    root=ET.parse(ore).getroot()
    curves=root.find("./Analytics/Analytic[@type='curves']")
    curves.remove(curves.find("./Parameter[@name='outputTodaysMarketCalibration']"))
    analytics=root.find('./Analytics')
    ET.SubElement(analytics,'Parameter',{'name':'outputTodaysMarketCalibration'}).text='N'
    ore.write_bytes(ET.tostring(root,encoding='utf-8',xml_declaration=True))
    monkeypatch.chdir(case)
    with pytest.raises(UnsupportedMinimalSetupRequest,
                       match='unsupported top-level Analytics parameters'):
        original_cli.resolve_minimal_setup_request(ore)
    assert not (case/'Output').exists()


def test_partial_manifest_status_reflects_curves_calibration_output_flag():
    enabled=original_cli._partial_report_status(calibration_reports_emitted=True)
    disabled=original_cli._partial_report_status(calibration_reports_emitted=False)
    assert 'calibration, joint path' in enabled
    assert 'market calibration report files are disabled by the curves analytic' in disabled


def test_ordinary_raw_only_route_writes_market_calibration_and_keeps_xva_gated(
    tmp_path,capsys,monkeypatch):
    case,input_dir=_relocated_case(tmp_path,aliases=True,selector='default',custom_outputs=True,
                                   reformat_simulation=True,reformat_source_xml=True)
    monkeypatch.chdir(case)
    assert main([str(input_dir/'ore.xml')])==255
    output=case/'Output'
    manifest=json.loads((output/'ingot_compatibility_xva.json').read_text())
    request=original_cli.resolve_minimal_setup_request(input_dir/'ore.xml')
    assert manifest['source_ore_xml_sha256']!=hashlib.sha256(
        (NATIVE/'ore.xml').read_bytes()).hexdigest()
    assert manifest['raw_input_sha256']['simulation.xml']==hashlib.sha256(
        request.files['simulation.xml'].read_bytes()).hexdigest()
    captured=capsys.readouterr()
    assert 'INGOT computed bounded diagnostics' in captured.out
    assert 'incomplete (simulation, xva)' in captured.out
    assert captured.err==''

    assert manifest['ordinary_request_complete'] is False
    assert manifest['blocked_analytics']==[
        ['simulation','original joint EUR/GBP/FX model and cube are not native-equivalent'],
        ['xva','source pathwise marks, closeout and native CVA gate remain open']]
    assert manifest['unavailable_report_details']==[]
    assert manifest['computed_market_calibration_reports']==[
        'todaysmarketcalibration.csv','todaysmarketcalibration_cashflows.csv']
    assert manifest['computed_pathwise_reports']==[
        'rawcube-custom.csv','netcube-custom.csv','exposure_nettingset_CPTY_A.csv',
        'exposure_trade_Swap_20y.csv','xva.csv']
    report_contract=manifest['analytic_report_contract']
    assert report_contract['requested_analytics']==[
        'npv','cashflow','curves','simulation','xva']
    assert report_contract['simulation']['required_intermediate_artifacts']==[
        'cube-custom.csv.gz','scenarios-custom.csv.gz']
    assert report_contract['simulation']['emitted_intermediate_artifacts']==[
        'cube-custom.csv.gz','scenarios-custom.csv.gz']
    assert report_contract['simulation']['status']==(
        'SOURCE_FORMAT_EMITTED_NATIVE_COMPARISON_PENDING')
    assert report_contract['simulation']['native_numerical_acceptance']=='NOT_RUN'
    assert manifest['computed_simulation_intermediates']==[
        'cube-custom.csv.gz','scenarios-custom.csv.gz']
    assert manifest['simulation_artifact_source_commit']==(
        'bf423b2bfe863914618ff8062a28c58038a0d0ab')
    for name in ('cube-custom.csv.gz','scenarios-custom.csv.gz'):
        payload=(output/name).read_bytes()
        assert payload.startswith(b'\x1f\x8b')
        assert manifest['simulation_artifact_sha256'][name]==hashlib.sha256(payload).hexdigest()
    from ingot.validation.fast.ore_simulation_artifacts import (
        read_ore_aggregation_scenario_data, read_ore_npv_cube)
    source_cube=read_ore_npv_cube(output/'cube-custom.csv.gz')
    source_scenarios=read_ore_aggregation_scenario_data(output/'scenarios-custom.csv.gz')
    assert source_cube.asof.isoformat()=='2016-02-05'
    assert len(source_cube.dates)==81 and source_cube.ids==('Swap_20y',)
    assert source_cube.dates[-1].isoformat()=='2056-08-07'
    assert source_cube.samples==1000 and source_cube.uses_double_precision is False
    assert source_cube.store_flows is False
    assert source_cube.store_credit_state_npvs==0
    assert source_scenarios.keys==(
        (0,'EUR-EONIA'),(0,'EUR-EURIBOR-6M'),(2,''))
    assert source_scenarios.values.shape==(81,1000,3)
    assert all(kind != 1 for kind, _ in source_scenarios.keys)
    assert any(value < 0 for value in source_cube.values.flat)
    assert all(value == 0 for value in source_cube.values[0,-1,:,0])
    with (output/'rawcube-custom.csv').open() as stream:
        raw_rows=list(csv.DictReader(stream))
    raw_first_future=raw_rows[1]
    expected_first_future=source_cube.values[0,0,0,0]
    assert raw_first_future['Value']==f'{expected_first_future:.4f}'
    assert float(raw_first_future['Value'])<0
    assert all(row['DateIndex']=='81' and row['Date']=='2056-08-07'
               and row['Value']=='0.0000' for row in raw_rows[-1000:])
    assert report_contract['xva']['requested_components']=={
        'CVA':True,'DVA':False,'FVA':False,'COLVA':False,
        'exposureProfiles':True,'exposureProfilesByTrade':True,
        'rawCube':True,'netCube':True}
    diagnostic_dva=report_contract['xva'][
        'reported_but_not_requested_components']['DVA']
    assert diagnostic_dva['classification']=='DIAGNOSTIC_ONLY'
    assert diagnostic_dva['requested'] is False
    assert diagnostic_dva['included_in_requested_acceptance'] is False
    assert diagnostic_dva['value_eur']==manifest['metrics_eur']['dva_diagnostic_not_requested']
    assert report_contract['xva']['native_numerical_acceptance']=='NOT_RUN'
    assert report_contract['full_requested_analytics_acceptance']=='NOT_ACHIEVED'
    assert manifest['sample_count_status']=='SAMPLE_COUNT_MATCH'
    assert manifest['path_count']==1000 and manifest['seed']==42
    assert manifest['metrics_eur']['scenario_t0']==manifest['metrics_eur']['ordinary_npv']
    assert manifest['high_precision_diagnostic_cube_sha256']==manifest['deflated_cube_sha256']
    assert manifest['float_cube_deflated_sha256']!=manifest['high_precision_diagnostic_cube_sha256']
    assert set(manifest['joint_path_state_sha256'])=={'EUR','GBP','GBPEUR'}
    assert max(manifest['calibration_max_abs_price_residuals'].values())<=1e-8
    assert all(len(value)==64 for value in manifest['joint_calibration_source_sha256'].values())
    assert manifest['native_ore_executable_run'] is False
    assert manifest['reference_outputs_read'] is False
    assert manifest['market_calibration_manifest']=={
        'yield_curve_ids':['EUR1D','GBP1D','EUR6M','GBP6M'],
        'fx_vol_ids':['EURGBP'],
        'ir_vol_ids':['SwaptionVolatility/EUR/EUR_SWPTN',
                      'SwaptionVolatility/GBP/GBP_SWPTN'],
        'helper_cashflow_rows':0,
    }
    assert manifest['native_ore_executable_run'] is False
    assert manifest['reference_outputs_read'] is False
    assert set(path.name for path in output.iterdir())=={
        'npv-custom.csv','flows-custom.csv','curves-custom.csv','todaysmarketcalibration.csv',
        'todaysmarketcalibration_cashflows.csv','ingot_compatibility_xva.json',
        'ingot_compatibility_cube.csv','ingot_compatibility_exposure.csv',
        'rawcube-custom.csv','netcube-custom.csv','exposure_nettingset_CPTY_A.csv',
        'exposure_trade_Swap_20y.csv','xva.csv','cube-custom.csv.gz','scenarios-custom.csv.gz',
        'log.txt'}
    calibration=(output/'todaysmarketcalibration.csv').read_text()
    assert len(calibration.splitlines())==223
    helper_cashflows=(output/'todaysmarketcalibration_cashflows.csv').read_text()
    assert helper_cashflows.splitlines()==[
        '#MarketObjectType,MarketObjectId,PillarDate,RateHelperType,MdLabel,'
        'CashflowNo,LegNo,PayDate,FlowType,Amount,Currency,Coupon,Accrual,'
        'AccrualStartDate,AccrualEndDate,AccruedAmount,fixingDate,fixingValue,'
        'Notional,DiscountFactor,PresentValue,FXRate(Local-Base),'
        'PresentValue(Base),BaseCurrency']
    assert [name for name,_ in manifest['blocked_analytics']]==['simulation','xva']
    assert 'fresh native comparison and full ORE acceptance remain gated' in manifest['report_status']
    with (output/'rawcube-custom.csv').open(newline='') as stream:
        reader=csv.reader(stream)
        assert next(reader)==['#Id','NettingSet','DateIndex','Date','Sample','Depth','Value']
        rows=list(reader)
    assert len(rows)==81001
    assert rows[0]==['Swap_20y','CPTY_A','0','2016-02-05','0','0','1335.2142']
    assert rows[-1][:6]==['Swap_20y','CPTY_A','81','2056-08-07','1000','0']
    cube=read_ore_npv_cube(output/'cube-custom.csv.gz')
    with (output/'ingot_compatibility_cube.csv').open(newline='') as stream:
        diagnostic=list(csv.DictReader(stream))
    assert diagnostic[0]['Value']==format(manifest['metrics_eur']['ordinary_npv'],'.17g')
    assert cube.t0_values[0]==float(format(float(diagnostic[0]['Value']),'.9g'))
    first_future=float(diagnostic[1]['Value'])
    assert float(np.float32(first_future))==cube.values[0,0,0,0]
    assert format(first_future,'.17g')==diagnostic[1]['Value']
    with (output/'netcube-custom.csv').open(newline='') as stream:
        reader=csv.reader(stream)
        assert next(reader)==['#Id','NettingSet','DateIndex','Date','Sample','Depth','Value']
        first=next(reader)
    assert first==['CPTY_A','','0','2016-02-05','0','0','1335.2142']
    with (output/'xva.csv').open(newline='') as stream:
        reader=csv.reader(stream)
        assert len(next(reader))==22
        assert len(list(reader))==2
    from scripts import run_ore_examples_fast as runner
    active=runner._analytics_from_file(input_dir/'ore.xml')
    partial, reports=runner._validate_minimal_setup_partial_outputs(
        output,input_dir/'ore.xml',active)
    assert partial['ordinary_request_complete'] is False
    assert reports['complete'] is True
    assert {item['file'] for item in reports['reports']} >= {
        'npv-custom.csv','flows-custom.csv','curves-custom.csv',
        'rawcube-custom.csv','netcube-custom.csv',
        'cube-custom.csv.gz','scenarios-custom.csv.gz'}
