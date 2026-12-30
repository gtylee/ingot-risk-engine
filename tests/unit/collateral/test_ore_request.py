from dataclasses import replace
from datetime import date
from hashlib import sha256
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters.ore_collateral_request import (
    resolve_ore_symmetric_mpor_request,
)
from ingot.collateral import MporCloseoutHorizon
from ingot.collateral.ore_request_errors import UnsupportedOreCollateralRequest
from ingot.collateral.ore_source_evidence import (
    GeneratedOutputArtifact,
    SOURCE_MARKET_REFERENCE_KEYS,
    SourceRunBinding,
    VerifiedSourceRunEvidence,
)
from ingot.scenario_identity import ScenarioIdentity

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
    assert lineage.market_source_lineage_sha256 is None
    assert "Setup.marketDataFile" in dict(lineage.unresolved_market_files)
    assert prereqs["market_source_lineage"].availability == "not_resolved"
    assert prereqs["source_trade_cube_content"].availability == "configured_not_loaded"
    assert prereqs["source_scenario_data_content"].availability == "configured_not_loaded"
    assert prereqs["daily_netting_marks"].availability == "not_materialized"
    assert prereqs["pathwise_collateral_index"].availability == "not_in_xml"
    assert prereqs["t0_netting_set_marks"].availability == "not_loaded"
    assert prereqs["marginal_trade_default_npvs"].availability == "not_loaded"
    partial_lineage = replace(
        lineage,
        market_source_files=(("Setup.marketDataFile", "market.txt", "a" * 64),),
        unresolved_market_files=(),
    )
    assert partial_lineage.market_source_lineage_sha256 is None

    with pytest.raises(UnsupportedOreCollateralRequest, match="source_trade_cube_content=configured_not_loaded"):
        request.require_source_prerequisites()
    arbitrary_strings = {name: f"verified:{name}" for name in prereqs}
    with pytest.raises(UnsupportedOreCollateralRequest, match="truthy strings are not evidence"):
        request.require_source_prerequisites(arbitrary_strings)
    synthetic = synthetic_resolved_market_request(request)
    with pytest.raises(UnsupportedOreCollateralRequest, match="market file lineage is unresolved"):
        synthetic_source_run_evidence(synthetic).validate_against(lineage)


def test_producer_sample_count_is_read_from_source_not_pinned_to_1000(tmp_path):
    folder = tmp_path / "Input"
    shutil.copytree(FIXTURE_ROOT, folder)
    simulation = folder / "simulation.xml"
    root = ET.parse(simulation).getroot()
    root.find("./Parameters/Samples").text = "16"
    ET.ElementTree(root).write(simulation, encoding="utf-8", xml_declaration=True)
    request = resolve(folder)
    assert request.source_lineage.simulation_samples == 16


def test_producer_grid_remains_bound_to_source_profile(tmp_path):
    folder = tmp_path / "Input"
    shutil.copytree(FIXTURE_ROOT, folder)
    simulation = folder / "simulation.xml"
    root = ET.parse(simulation).getroot()
    root.find("./Parameters/Grid").text = "289,2W"
    ET.ElementTree(root).write(simulation, encoding="utf-8", xml_declaration=True)
    with pytest.raises(UnsupportedOreCollateralRequest, match="producer simulation settings"):
        resolve(folder)


def synthetic_resolved_market_request(request):
    """Attach synthetic-only source hashes to test the complete evidence contract."""
    fields = SOURCE_MARKET_REFERENCE_KEYS
    market_files = tuple(
        (name, f"synthetic/{name}", sha256(f"synthetic bytes for {name}".encode()).hexdigest())
        for name in fields
    )
    lineage = replace(
        request.source_lineage,
        market_source_files=market_files,
        unresolved_market_files=(),
    )
    prerequisites = tuple(
        replace(item, availability="resolved") if item.name == "market_source_lineage" else item
        for item in request.prerequisites
    )
    return replace(request, source_lineage=lineage, prerequisites=prerequisites)


def synthetic_source_run_evidence(request):
    lineage = request.source_lineage
    path_ids = tuple(range(lineage.simulation_samples))
    identity = ScenarioIdentity(
        run_id="synthetic-ingot-run-001",
        base_currency=lineage.producer_base_currency,
        measure_currency=lineage.producer_base_currency,
        measure="riskNeutral",
        clock_reference_date=lineage.producer_asof_date,
        day_counter="ACT/365F",
        path_ids=path_ids,
    )
    ordered_dates = (lineage.producer_asof_date, date(2016, 2, 19), date(2016, 3, 4))
    cube_bytes = b"synthetic generated INGOT trade cube\n"
    scenario_bytes = b"synthetic generated INGOT scenario data\n"
    binding = SourceRunBinding.for_run(
        identity=identity,
        ordered_dates=ordered_dates,
        ordered_path_ids=path_ids,
        producer_request_sha256=lineage.producer_request_sha256,
        expected_sibling_request_sha256=lineage.expected_sibling_request_sha256,
        market_source_lineage_sha256=lineage.market_source_lineage_sha256,
        trade_cube_sha256=sha256(cube_bytes).hexdigest(),
        scenario_data_sha256=sha256(scenario_bytes).hexdigest(),
    )
    return VerifiedSourceRunEvidence(
        identity=identity,
        ordered_dates=ordered_dates,
        ordered_path_ids=path_ids,
        run_binding=binding,
        trade_cube=GeneratedOutputArtifact(
            role="trade_cube",
            relative_path=lineage.expected_cube_artifact,
            content=cube_bytes,
            run_binding=binding,
        ),
        scenario_data=GeneratedOutputArtifact(
            role="scenario_data",
            relative_path=lineage.expected_scenario_artifact,
            content=scenario_bytes,
            run_binding=binding,
        ),
    )


def test_typed_source_evidence_binds_artifact_bytes_identity_axes_and_sibling_request():
    request = synthetic_resolved_market_request(resolve())
    evidence = synthetic_source_run_evidence(request)

    evidence.validate_against(request.source_lineage)
    assert evidence.trade_cube.sha256 == "442a61ce2fbd9a4013a78021accd100d7997fa592bcd01dc690e7447657dcacd"
    assert evidence.scenario_data.sha256 != evidence.trade_cube.sha256
    with pytest.raises(UnsupportedOreCollateralRequest, match="daily_netting_marks=not_materialized"):
        request.require_source_prerequisites(evidence)


@pytest.mark.parametrize(
    ("binding_field", "value", "message"),
    [
        ("expected_sibling_request_sha256", "0" * 64, "identity or ordered lineage binding"),
        ("market_source_lineage_sha256", "1" * 64, "identity or ordered lineage binding"),
        ("producer_request_sha256", "2" * 64, "identity or ordered lineage binding"),
    ],
)
def test_source_evidence_rejects_mismatched_request_or_market_lineage(binding_field, value, message):
    request = synthetic_resolved_market_request(resolve())
    evidence = synthetic_source_run_evidence(request)
    wrong_binding = replace(evidence.run_binding, **{binding_field: value})
    evidence = replace(evidence, run_binding=wrong_binding)
    with pytest.raises(UnsupportedOreCollateralRequest, match=message):
        evidence.validate_against(request.source_lineage)


def test_source_evidence_rejects_changed_sibling_and_market_source_inputs():
    request = synthetic_resolved_market_request(resolve())
    evidence = synthetic_source_run_evidence(request)
    source_hashes = dict(request.source_lineage.source_sha256)

    changed_sibling_hashes = dict(source_hashes)
    changed_sibling_hashes["consumer_netting_xml"] = "a" * 64
    changed_sibling = replace(
        request.source_lineage,
        source_sha256=tuple(sorted(changed_sibling_hashes.items())),
    )
    with pytest.raises(UnsupportedOreCollateralRequest, match="ordered lineage binding"):
        evidence.validate_against(changed_sibling)

    changed_market_hashes = dict(source_hashes)
    changed_market_hashes["producer_ore_xml"] = "b" * 64
    changed_market = replace(
        request.source_lineage,
        source_sha256=tuple(sorted(changed_market_hashes.items())),
    )
    with pytest.raises(UnsupportedOreCollateralRequest, match="ordered lineage binding"):
        evidence.validate_against(changed_market)

    raw_market_files = list(request.source_lineage.market_source_files)
    name, reference, _ = raw_market_files[0]
    raw_market_files[0] = (name, reference, "c" * 64)
    changed_raw_market = replace(request.source_lineage, market_source_files=tuple(raw_market_files))
    with pytest.raises(UnsupportedOreCollateralRequest, match="ordered lineage binding"):
        evidence.validate_against(changed_raw_market)


def test_resolver_hashes_explicit_raw_market_inputs_when_present(tmp_path):
    case_input = tmp_path / "Example" / "Input"
    shutil.copytree(FIXTURE_ROOT, case_input)
    shared_input = tmp_path / "Input"
    shared_input.mkdir()
    filenames = (
        "market_20160205.txt", "fixings_20160205.txt", "curveconfig.xml", "conventions.xml",
        "todaysmarket.xml", "pricingengine.xml",
    )
    for filename in filenames:
        (shared_input / filename).write_bytes(f"raw source: {filename}\n".encode())

    request = resolve(case_input)
    lineage = request.source_lineage
    market_files = {name: (reference, digest) for name, reference, digest in lineage.market_source_files}
    assert not lineage.unresolved_market_files
    assert lineage.market_source_lineage_sha256 is not None
    assert market_files["Setup.marketDataFile"][0] == "../../Input/market_20160205.txt"
    assert market_files["Setup.marketDataFile"][1] == sha256(
        (shared_input / "market_20160205.txt").read_bytes(),
    ).hexdigest()
    first_lineage_digest = lineage.market_source_lineage_sha256

    (shared_input / "market_20160205.txt").write_text("changed market quotes\n")
    changed = resolve(case_input).source_lineage
    assert changed.market_source_lineage_sha256 != first_lineage_digest


def test_source_evidence_rejects_date_order_and_identity_axis_mismatches():
    request = synthetic_resolved_market_request(resolve())
    evidence = synthetic_source_run_evidence(request)
    with pytest.raises(UnsupportedOreCollateralRequest, match="start at producer as-of"):
        replace(evidence, ordered_dates=(date(2016, 2, 6), date(2016, 2, 19))).validate_against(
            request.source_lineage,
        )
    with pytest.raises(UnsupportedOreCollateralRequest, match="strictly increasing"):
        replace(evidence, ordered_dates=(request.asof_date, date(2016, 2, 19), date(2016, 2, 19))).validate_against(
            request.source_lineage,
        )
    with pytest.raises(UnsupportedOreCollateralRequest, match="clock date does not match"):
        wrong_identity = replace(evidence.identity, clock_reference_date=date(2016, 2, 6))
        replace(evidence, identity=wrong_identity).validate_against(request.source_lineage)
    with pytest.raises(UnsupportedOreCollateralRequest, match="identity or ordered lineage binding"):
        wrong_identity = replace(evidence.identity, run_id="different-source-run")
        replace(evidence, identity=wrong_identity).validate_against(request.source_lineage)


def test_source_evidence_rejects_reordered_paths_missing_artifacts_and_wrong_artifact_path():
    request = synthetic_resolved_market_request(resolve())
    evidence = synthetic_source_run_evidence(request)
    swapped = (1, 0) + evidence.ordered_path_ids[2:]
    with pytest.raises(UnsupportedOreCollateralRequest, match="path IDs do not match"):
        replace(evidence, ordered_path_ids=swapped).validate_against(request.source_lineage)
    with pytest.raises(UnsupportedOreCollateralRequest, match="missing generated trade_cube"):
        replace(evidence, trade_cube=None).validate_against(request.source_lineage)
    wrong_path = replace(evidence.trade_cube, relative_path="Output/other/cube.csv.gz")
    with pytest.raises(UnsupportedOreCollateralRequest, match="does not match the bound source artifact"):
        replace(evidence, trade_cube=wrong_path).validate_against(request.source_lineage)
    wrong_binding = replace(evidence.scenario_data.run_binding, run_id="another-run")
    wrong_scenario = replace(evidence.scenario_data, run_binding=wrong_binding)
    with pytest.raises(UnsupportedOreCollateralRequest, match="run lineage does not match"):
        replace(evidence, scenario_data=wrong_scenario).validate_against(request.source_lineage)
    altered_bytes = replace(evidence.scenario_data, content=b"different output bytes\n")
    with pytest.raises(UnsupportedOreCollateralRequest, match="bytes do not match the bound artifact digest"):
        replace(evidence, scenario_data=altered_bytes).validate_against(request.source_lineage)


def test_generated_artifacts_require_nonempty_bytes_and_safe_relative_paths():
    binding = synthetic_source_run_evidence(synthetic_resolved_market_request(resolve())).run_binding
    with pytest.raises(ValueError, match="non-empty bytes"):
        GeneratedOutputArtifact("trade_cube", "Output/cube.csv.gz", b"", binding)
    with pytest.raises(ValueError, match="normalized relative POSIX path"):
        GeneratedOutputArtifact("trade_cube", "../cube.csv.gz", b"bytes", binding)


def test_synthetic_alternate_netting_xml_preserves_directional_terms_and_fails_kernel_adaptation(tmp_path):
    alternate = tmp_path / "alternate" / "Input"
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


def test_source_receive_and_pay_spreads_reach_sign_aware_kernel_terms(tmp_path):
    alternate = tmp_path / "spread_terms" / "Input"
    shutil.copytree(FIXTURE_ROOT, alternate)
    netting_path = alternate / "netting_mpor.xml"
    root = ET.parse(netting_path).getroot()
    cpty_b = next(node for node in root.findall("./NettingSet")
                  if node.findtext("./NettingSetId") == "CPTY_B")
    details = cpty_b.find("./CSADetails")
    details.find("./MinimumTransferAmountPay").text = "4000000"
    details.find("./MinimumTransferAmountReceive").text = "4000000"
    details.find("./CollateralCompoundingSpreadReceive").text = "0.01"
    details.find("./CollateralCompoundingSpreadPay").text = "0.02"
    ET.ElementTree(root).write(netting_path, encoding="utf-8", xml_declaration=True)

    source_terms = resolve(alternate).netting_set("CPTY_B")
    kernel_terms = source_terms.to_kernel_terms(
        flat_remuneration_rate=0.05, transfer_settlement_lag_days=1,
    )
    assert kernel_terms.remuneration_rate == 0.05
    assert kernel_terms.remuneration_spread_receive == 0.01
    assert kernel_terms.remuneration_spread_pay == 0.02


def test_lineage_mismatch_and_non_bothpay_override_fail_closed(tmp_path):
    alternate = tmp_path / "bad_consumer" / "Input"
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
    bad_mode = tmp_path / "bad_mode" / "Input"
    shutil.copytree(FIXTURE_ROOT, bad_mode)
    ET.ElementTree(root).write(bad_mode / "ore_mpor.xml", encoding="utf-8", xml_declaration=True)
    with pytest.raises(UnsupportedOreCollateralRequest, match="BothPay"):
        resolve(bad_mode)


def test_legacy_mpor_does_not_read_valid_csa_decoys_beside_misplaced_entrypoints(tmp_path):
    config = tmp_path / "Config"
    shutil.copytree(FIXTURE_ROOT, config)
    # Old source-relative sibling lookup would accept the valid complete
    # source in Config. Actual Setup.inputPath=Input resolves elsewhere.
    with pytest.raises(UnsupportedOreCollateralRequest, match="source case layout"):
        resolve(config)
