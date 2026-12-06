import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from ingot.cli import main
from ingot.adapters import minimal_setup_original_cli as original_cli
from ingot.validation.fast.ore_simulation_artifacts import read_ore_npv_cube


NATIVE=Path('/Users/gordonlee/Documents/Engine/Examples/MinimalSetup/Input')
PINNED=Path('/private/tmp/pythonore-e2dff507c/Examples/MinimalSetup/Input')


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


def test_one_argument_original_cli_routes_to_scoped_diagnostic_then_fails_full_gate(monkeypatch):
    calls=[]
    monkeypatch.setattr(original_cli,"is_original_minimal_setup_ore",lambda path: True)
    monkeypatch.setattr(original_cli,"run_original_minimal_setup_cli",
                        lambda path: calls.append(path) or {
                            "blocked_analytics":(("simulation","scope"),("xva","scope")),
                            "unavailable_report_details":(("curves:today_market_calibration","scope"),)})
    assert main([str(NATIVE/'ore.xml')])==2
    assert calls==[NATIVE/'ore.xml']


def test_ordinary_cli_rejects_incomplete_compatibility_flags(tmp_path):
    assert main([str(NATIVE/'ore.xml'),'--minimal-setup-compatibility'])==2
    assert main([str(NATIVE/'ore.xml'),'--diagnostic-output',str(tmp_path)])==2
    assert not list(tmp_path.iterdir())


def test_packaged_selector_view_uses_only_source_files_and_exact_selector_transform():
    with original_cli._packaged_default_selector_view(NATIVE) as companion:
        assert (companion/'ore.xml').read_bytes()==(
            NATIVE/'ore.xml').read_bytes().replace(b'>libor</Parameter>',b'>default</Parameter>')
        assert all((companion/name).read_bytes()==(NATIVE/name).read_bytes()
                   for name in original_cli._SOURCE_FILES if name!='ore.xml')


def test_packaged_selector_view_rejects_changed_raw_ore(tmp_path):
    changed=tmp_path/'Input'
    changed.mkdir()
    (changed/'ore.xml').write_bytes((NATIVE/'ore.xml').read_bytes().replace(b'libor',b'other'))
    try:
        with original_cli._packaged_default_selector_view(changed):
            raise AssertionError("changed source unexpectedly accepted")
    except ValueError as exc:
        assert "unchanged packaged MinimalSetup ore.xml" in str(exc)


def test_ordinary_raw_only_route_writes_market_calibration_and_keeps_xva_gated(
    tmp_path,capsys):
    input_dir=tmp_path/'Input'
    input_dir.mkdir()
    for name in original_cli._SOURCE_FILES:
        shutil.copyfile(NATIVE/name,input_dir/name)
    assert main([str(input_dir/'ore.xml')])==2
    output=tmp_path/'Output'
    manifest=json.loads((output/'ingot_compatibility_xva.json').read_text())
    assert capsys.readouterr().err==(
        'Computed MinimalSetup bounded diagnostics; the original request remains '
        'incomplete (simulation, xva).\n')

    assert manifest['ordinary_request_complete'] is False
    assert manifest['blocked_analytics']==[
        ['simulation','original joint EUR/GBP/FX model and cube are not native-equivalent'],
        ['xva','source pathwise marks, closeout and native CVA gate remain open']]
    assert manifest['unavailable_report_details']==[]
    assert manifest['computed_market_calibration_reports']==[
        'todaysmarketcalibration.csv','todaysmarketcalibration_cashflows.csv']
    assert manifest['computed_pathwise_reports']==[
        'rawcube.csv','netcube.csv','exposure_nettingset_CPTY_A.csv',
        'exposure_trade_Swap_20y.csv','xva.csv']
    report_contract=manifest['analytic_report_contract']
    assert report_contract['requested_analytics']==['simulation','xva']
    assert report_contract['simulation']['required_intermediate_artifacts']==[
        'cube.csv.gz','scenariodata.csv.gz']
    assert report_contract['simulation']['emitted_intermediate_artifacts']==[
        'cube.csv.gz','scenariodata.csv.gz']
    assert report_contract['simulation']['status']==(
        'SOURCE_FORMAT_EMITTED_NATIVE_COMPARISON_PENDING')
    assert report_contract['simulation']['native_numerical_acceptance']=='NOT_RUN'
    assert manifest['computed_simulation_intermediates']==[
        'cube.csv.gz','scenariodata.csv.gz']
    assert manifest['simulation_artifact_source_commit']==(
        'bf423b2bfe863914618ff8062a28c58038a0d0ab')
    for name in ('cube.csv.gz','scenariodata.csv.gz'):
        payload=(output/name).read_bytes()
        assert payload.startswith(b'\x1f\x8b')
        assert manifest['simulation_artifact_sha256'][name]==hashlib.sha256(payload).hexdigest()
    from ingot.validation.fast.ore_simulation_artifacts import (
        read_ore_aggregation_scenario_data, read_ore_npv_cube)
    source_cube=read_ore_npv_cube(output/'cube.csv.gz')
    source_scenarios=read_ore_aggregation_scenario_data(output/'scenariodata.csv.gz')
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
    with (output/'rawcube.csv').open() as stream:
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
        'npv.csv','flows.csv','curves.csv','todaysmarketcalibration.csv',
        'todaysmarketcalibration_cashflows.csv','ingot_compatibility_xva.json',
        'ingot_compatibility_cube.csv','ingot_compatibility_exposure.csv',
        'rawcube.csv','netcube.csv','exposure_nettingset_CPTY_A.csv',
        'exposure_trade_Swap_20y.csv','xva.csv','cube.csv.gz','scenariodata.csv.gz'}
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
    with (output/'rawcube.csv').open(newline='') as stream:
        reader=csv.reader(stream)
        assert next(reader)==['#Id','NettingSet','DateIndex','Date','Sample','Depth','Value']
        rows=list(reader)
    assert len(rows)==81001
    assert rows[0]==['Swap_20y','CPTY_A','0','2016-02-05','0','0','1335.2142']
    assert rows[-1][:6]==['Swap_20y','CPTY_A','81','2056-08-07','1000','0']
    cube=read_ore_npv_cube(output/'cube.csv.gz')
    with (output/'ingot_compatibility_cube.csv').open(newline='') as stream:
        diagnostic=list(csv.DictReader(stream))
    assert diagnostic[0]['Value']==format(manifest['metrics_eur']['ordinary_npv'],'.17g')
    assert cube.t0_values[0]==float(format(float(diagnostic[0]['Value']),'.9g'))
    first_future=float(diagnostic[1]['Value'])
    assert float(np.float32(first_future))==cube.values[0,0,0,0]
    assert format(first_future,'.17g')==diagnostic[1]['Value']
    with (output/'netcube.csv').open(newline='') as stream:
        reader=csv.reader(stream)
        assert next(reader)==['#Id','NettingSet','DateIndex','Date','Sample','Depth','Value']
        first=next(reader)
    assert first==['CPTY_A','','0','2016-02-05','0','0','1335.2142']
    with (output/'xva.csv').open(newline='') as stream:
        reader=csv.reader(stream)
        assert len(next(reader))==22
        assert len(list(reader))==2
