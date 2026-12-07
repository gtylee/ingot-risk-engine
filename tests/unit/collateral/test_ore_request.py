from datetime import date
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_collateral_request import (
    UnsupportedOreCollateralRequest,
    resolve_ore_symmetric_mpor_request,
)
from ingot.collateral import MporCloseoutHorizon

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "exposure_with_collateral" / "Input"


def resolve(input_root=FIXTURE_ROOT):
    return resolve_ore_symmetric_mpor_request(
        input_root / "ore_mpor.xml", input_root / "ore.xml",
    )


def test_pinned_exposure_with_collateral_xml_resolves_both_csas_and_consumer_contract():
    request = resolve()
    by_id = {terms.netting_set_id: terms for terms in request.netting_sets}

    assert request.asof_date == date(2016, 2, 5)
    assert request.base_currency == "EUR"
    assert request.calculation_type == "Symmetric"
    assert request.requested_mpor_mode is None
    assert request.resolved_mpor_mode == "ActualDate"
    assert request.mpor_mode_resolution == "pinned_source_default"
    assert request.requested_cashflow_mode is None
    assert request.resolved_cashflow_mode == "BothPay"
    assert request.cashflow_mode_resolution == "pinned_actual_date_default"
    assert request.pfe_quantile == 0.95
    assert request.allocation_method == "Marginal"
    assert request.marginal_allocation_limit == 1.0
    assert request.exposure_profiles and request.exposure_profiles_by_trade
    assert request.cva_requested and not request.dva_requested and not request.fva_requested
    assert request.collateral_balance_file is None

    assert tuple(by_id) == ("CPTY_A", "CPTY_B")
    assert by_id["CPTY_A"].currency == "EUR"
    assert by_id["CPTY_A"].remuneration_index == "EUR-EONIA"
    assert by_id["CPTY_A"].threshold_pay == by_id["CPTY_A"].threshold_receive == 0.0
    assert by_id["CPTY_A"].minimum_transfer_amount_pay == 0.0
    assert by_id["CPTY_A"].minimum_transfer_amount_receive == 0.0
    assert by_id["CPTY_B"].minimum_transfer_amount_pay == 5_000_000.0
    assert by_id["CPTY_B"].minimum_transfer_amount_receive == 5_000_000.0
    assert by_id["CPTY_A"].call_frequency == by_id["CPTY_A"].post_frequency == "1D"
    assert by_id["CPTY_A"].margin_period_of_risk == "2W"
    assert by_id["CPTY_A"].margin_period_days == 14
    assert request.closeout_horizon("CPTY_A") == MporCloseoutHorizon("2W", 14)
    assert by_id["CPTY_A"].eligible_collateral_currencies == ("EUR",)
    kernel_terms = by_id["CPTY_A"].to_kernel_terms(
        flat_remuneration_rate=0.0, transfer_settlement_lag_days=7,
    )
    assert kernel_terms.settlement_lag_days == 7
    assert by_id["CPTY_A"].closeout_horizon == MporCloseoutHorizon("2W", 14)
    with pytest.raises(TypeError, match="transfer_settlement_lag_days"):
        by_id["CPTY_A"].to_kernel_terms(flat_remuneration_rate=0.0)


def test_request_resolves_calendar_day_call_post_and_closeout_dates_and_t0_vm():
    request = resolve()
    asof = request.asof_date

    assert request.call_dates("CPTY_A", date(2016, 2, 8)) == (
        date(2016, 2, 6), date(2016, 2, 7), date(2016, 2, 8),
    )
    assert request.netting_set("CPTY_A").post_dates(asof, date(2016, 2, 7)) == (
        date(2016, 2, 6), date(2016, 2, 7),
    )
    assert request.closeout_date("CPTY_A", date(2016, 2, 10)) == date(2016, 2, 24)
    assert request.initial_collateral("CPTY_A", 12_000_000).initial_vm == 12_000_000
    assert request.initial_collateral("CPTY_A", -7_000_000).initial_vm == -7_000_000
    assert request.initial_collateral("CPTY_B", 4_000_000).initial_vm == 0.0
    assert request.initial_collateral("CPTY_B", 6_000_000).initial_vm == 6_000_000


def test_source_cube_lineage_is_bound_but_runtime_artifact_availability_is_not_claimed():
    request = resolve()
    lineage = request.source_lineage
    prereqs = {item.name: item for item in request.prerequisites}

    assert lineage.producer_output_path == "Output/nocollateral"
    assert lineage.consumer_output_path == "Output/vm_mpor"
    assert lineage.consumer_cube_reference == "../nocollateral/cube.csv.gz"
    assert lineage.consumer_scenario_reference == "../nocollateral/scenariodata.csv.gz"
    assert lineage.expected_cube_artifact == "Output/nocollateral/cube.csv.gz"
    assert lineage.expected_scenario_artifact == "Output/nocollateral/scenariodata.csv.gz"
    assert lineage.producer_portfolio_file == "portfolio.xml"
    assert lineage.producer_simulation_file == "simulation.xml"
    assert lineage.producer_simulation_active and lineage.producer_store_flows
    assert lineage.simulation_grid_count == 290 and lineage.simulation_grid_period == "2W"
    assert lineage.simulation_discretization == "Exact"
    assert lineage.simulation_scenario == "Simple"
    assert lineage.simulation_calendar == ("EUR", "USD", "GBP", "CHF")
    assert lineage.simulation_seed == 42 and lineage.simulation_samples == 1000
    assert dict(lineage.source_sha256)["consumer_ore_xml"] == (
        "c126695d4d6bccd15d071c04b480182fd0fda237221f4ed8e30726f525cdf305"
    )
    assert prereqs["source_trade_cube_content"].availability == "configured_not_loaded"
    assert prereqs["source_scenario_data_content"].availability == "configured_not_loaded"
    assert prereqs["daily_netting_marks"].availability == "not_materialized"
    assert prereqs["pathwise_collateral_index"].availability == "not_in_xml"
    assert prereqs["t0_netting_set_marks"].availability == "not_loaded"
    assert prereqs["marginal_trade_default_npvs"].availability == "not_loaded"

    with pytest.raises(UnsupportedOreCollateralRequest, match="source_trade_cube_content=configured_not_loaded"):
        request.require_source_prerequisites()
    verified = {name: f"verified:{name}" for name in prereqs}
    request.require_source_prerequisites(verified)
    with pytest.raises(UnsupportedOreCollateralRequest, match="unknown source prerequisite"):
        request.require_source_prerequisites({"invented_artifact": "verified"})


def test_synthetic_alternate_netting_xml_preserves_directional_terms_and_fails_kernel_adaptation(tmp_path):
    alternate = tmp_path / "alternate"
    shutil.copytree(FIXTURE_ROOT, alternate)
    netting_path = alternate / "netting_mpor.xml"
    root = ET.parse(netting_path).getroot()
    cpty_b = next(node for node in root.findall("./NettingSet")
                  if node.findtext("./NettingSetId") == "CPTY_B")
    details = cpty_b.find("./CSADetails")
    details.find("./ThresholdPay").text = "2000000"
    details.find("./ThresholdReceive").text = "1000000"
    details.find("./MinimumTransferAmountPay").text = "4000000"
    details.find("./MinimumTransferAmountReceive").text = "3000000"
    details.find("./MarginingFrequency/CallFrequency").text = "2D"
    details.find("./MarginingFrequency/PostFrequency").text = "2D"
    details.find("./MarginPeriodOfRisk").text = "3W"
    ET.ElementTree(root).write(netting_path, encoding="utf-8", xml_declaration=True)

    request = resolve(alternate)
    terms = request.netting_set("CPTY_B")
    assert terms.threshold_pay == 2_000_000
    assert terms.threshold_receive == 1_000_000
    assert terms.minimum_transfer_amount_pay == 4_000_000
    assert terms.minimum_transfer_amount_receive == 3_000_000
    assert terms.margin_period_days == 21
    assert request.call_dates("CPTY_B", date(2016, 2, 12)) == (
        date(2016, 2, 7), date(2016, 2, 9), date(2016, 2, 11),
    )
    assert request.initial_collateral("CPTY_B", 5_000_000).initial_vm == 4_000_000
    assert request.initial_collateral("CPTY_B", 3_000_000).initial_vm == 0.0
    assert request.initial_collateral("CPTY_B", -8_000_000).initial_vm == -6_000_000
    with pytest.raises(UnsupportedOreCollateralRequest, match="directional MTA"):
        terms.to_kernel_terms(flat_remuneration_rate=0.0, transfer_settlement_lag_days=7)
    assert dict(request.source_lineage.source_sha256)["consumer_netting_xml"] != (
        dict(resolve().source_lineage.source_sha256)["consumer_netting_xml"]
    )


def test_lineage_mismatch_and_non_bothpay_override_fail_closed(tmp_path):
    alternate = tmp_path / "bad_consumer"
    shutil.copytree(FIXTURE_ROOT, alternate)
    ore_path = alternate / "ore_mpor.xml"
    root = ET.parse(ore_path).getroot()
    xva = root.find("./Analytics/Analytic[@type='xva']")
    xva.find("./Parameter[@name='cubeFile']").text = "../other/cube.csv.gz"
    ET.ElementTree(root).write(ore_path, encoding="utf-8", xml_declaration=True)
    with pytest.raises(UnsupportedOreCollateralRequest, match="do not resolve to the configured producer outputs"):
        resolve(alternate)

    root = ET.parse(FIXTURE_ROOT / "ore_mpor.xml").getroot()
    xva = root.find("./Analytics/Analytic[@type='xva']")
    ET.SubElement(xva, "Parameter", name="MporCashFlowMode").text = "Gap"
    bad_mode = tmp_path / "bad_mode"
    shutil.copytree(FIXTURE_ROOT, bad_mode)
    ET.ElementTree(root).write(bad_mode / "ore_mpor.xml", encoding="utf-8", xml_declaration=True)
    with pytest.raises(UnsupportedOreCollateralRequest, match="BothPay"):
        resolve(bad_mode)
