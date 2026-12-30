"""Source-bound parser for the ORE ExposureWithCollateral request."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_csa_source import bind_ore_csa_source
from ingot.adapters.ore_run_paths import OreRunPaths, source_case_directory

from ingot.collateral.ore_request_errors import UnsupportedOreCollateralRequest
from ingot.collateral.ore_request_types import OreSymmetricMporRequest
from ingot.collateral.ore_source_evidence import (
    SOURCE_MARKET_REFERENCE_KEYS, SourceCubeLineage, SourcePrerequisite,
)
from .ore_collateral_request_xml import (
    _analytics, _finite_parameter, _load_xml, _normalize_relative,
    _named_parameters, _parse_date, _parse_netting_sets, _parse_simulation, _relative_output,
    _required_text,
    _resolve_plain_input_reference, _yes_no, _plain_filename,
)

def require_legacy_mpor_source_layout(entrypoint: Path, root: ET.Element, *,
                                      paths: OreRunPaths | None = None) -> Path:
    """Legacy paired receipts are defined only for sibling XMLs in case/Input."""
    try:
        selected = paths or OreRunPaths.bind(entrypoint, root)
        selected.assert_entrypoint(entrypoint)
    except ValueError as exc:
        raise UnsupportedOreCollateralRequest(str(exc)) from exc
    if (selected.input_dir != Path(entrypoint).resolve().parent
            or selected.launch_dir != source_case_directory(entrypoint)
            or selected.source_layout_differs):
        raise UnsupportedOreCollateralRequest(
            "legacy MPOR predecessor requires configured Input beside both entrypoints in the source case layout")
    return selected.input_dir


def resolve_ore_symmetric_mpor_request(
    consumer_ore_xml: Path,
    producer_ore_xml: Path,
) -> OreSymmetricMporRequest:
    """Resolve the pinned Example 48-style producer/consumer XML relationship.

    `consumer_ore_xml` is the MPOR XVA entrypoint; `producer_ore_xml` is the
    source simulation entrypoint. Their referenced CSA, portfolio and
    simulation XML files are resolved inside the shared configured Input,
    with both entrypoints required in that directory. Generated outputs are
    not opened or inferred to be available.
    """
    consumer_path, consumer_root, consumer_sha = _load_xml(consumer_ore_xml, "consumer ORE XML")
    producer_path, producer_root, producer_sha = _load_xml(producer_ore_xml, "producer ORE XML")
    consumer_setup = _named_parameters(consumer_root, "./Setup/Parameter", "consumer Setup")
    producer_setup = _named_parameters(producer_root, "./Setup/Parameter", "producer Setup")
    if consumer_root.tag != "ORE" or producer_root.tag != "ORE":
        raise UnsupportedOreCollateralRequest("consumer and producer XML roots must both be ORE")
    consumer_asof = _parse_date(consumer_setup.get("asofDate", ""), "consumer Setup asofDate")
    producer_asof = _parse_date(producer_setup.get("asofDate", ""), "producer Setup asofDate")
    if consumer_asof != producer_asof:
        raise UnsupportedOreCollateralRequest("producer and consumer asofDate must match exactly")
    if consumer_setup.get("inputPath") != "Input" or producer_setup.get("inputPath") != "Input":
        raise UnsupportedOreCollateralRequest("source profile requires Input for both ORE entrypoints")

    consumer_input = require_legacy_mpor_source_layout(consumer_path, consumer_root)
    producer_input = require_legacy_mpor_source_layout(producer_path, producer_root)
    if consumer_input != producer_input:
        raise UnsupportedOreCollateralRequest("legacy MPOR producer and consumer require the same source Input directory")

    consumer_analytics = _analytics(consumer_root, "consumer")
    producer_analytics = _analytics(producer_root, "producer")
    consumer_xva = consumer_analytics.get("xva")
    producer_sim = producer_analytics.get("simulation")
    if consumer_xva is None or _yes_no(consumer_xva.get("active", ""), "consumer xva active") is not True:
        raise UnsupportedOreCollateralRequest("consumer XVA analytic must be active")
    if "simulation" not in consumer_analytics or _yes_no(
            consumer_analytics["simulation"].get("active", ""), "consumer simulation active"):
        raise UnsupportedOreCollateralRequest("consumer simulation must be inactive; this request consumes producer outputs")
    if producer_sim is None or _yes_no(producer_sim.get("active", ""), "producer simulation active") is not True:
        raise UnsupportedOreCollateralRequest("producer simulation analytic must be active")

    allowed_xva = {
        "active", "csaFile", "cubeFile", "scenarioFile", "baseCurrency",
        "exposureProfiles", "exposureProfilesByTrade", "quantile", "calculationType",
        "allocationMethod", "marginalAllocationLimit", "exerciseNextBreak", "cva", "dva",
        "dvaName", "fva", "fvaBorrowingCurve", "fvaLendingCurve", "colva",
        "collateralFloor", "rawCubeOutputFile", "netCubeOutputFile",
        "MporMode", "MporCashFlowMode", "collateralBalancesFile",
    }
    if set(consumer_xva) - allowed_xva:
        raise UnsupportedOreCollateralRequest(
            f"unsupported consumer XVA parameters: {sorted(set(consumer_xva) - allowed_xva)}")
    optional_xva = {"MporMode", "MporCashFlowMode", "collateralBalancesFile"}
    if allowed_xva - optional_xva != set(consumer_xva) - optional_xva:
        missing = (allowed_xva - optional_xva) - set(consumer_xva)
        raise UnsupportedOreCollateralRequest(f"consumer XVA parameters are missing: {sorted(missing)}")

    producer_sim_parameters = {
        "active", "simulationConfigFile", "pricingEnginesFile", "baseCurrency",
        "storeFlows", "cubeFile", "aggregationScenarioDataFileName",
    }
    if set(producer_sim) != producer_sim_parameters:
        raise UnsupportedOreCollateralRequest("producer simulation parameters differ from the pinned source contract")

    calculation_type = consumer_xva.get("calculationType", "")
    if calculation_type != "Symmetric":
        raise UnsupportedOreCollateralRequest("only the source Symmetric MPOR calculation is supported")
    requested_mpor_mode = consumer_xva.get("MporMode")
    resolved_mpor_mode = requested_mpor_mode or "ActualDate"
    if resolved_mpor_mode != "ActualDate":
        raise UnsupportedOreCollateralRequest("only the source ActualDate MPOR mode is represented")
    mpor_mode_resolution = "explicit_xva_parameter" if requested_mpor_mode is not None else "pinned_source_default"
    requested_mode = consumer_xva.get("MporCashFlowMode")
    if requested_mode is not None and requested_mode != "BothPay":
        raise UnsupportedOreCollateralRequest("only MporCashFlowMode=BothPay is represented")
    cashflow_mode = requested_mode or "BothPay"
    mode_resolution = "explicit_xva_parameter" if requested_mode is not None else "pinned_actual_date_default"

    csa_ref = consumer_xva.get("csaFile", "")
    try:
        csa = bind_ore_csa_source(consumer_path, consumer_root, csa_ref, label="consumer CSA XML")
        csa_root = ET.fromstring(csa.contents)
    except (ValueError, ET.ParseError) as exc:
        raise UnsupportedOreCollateralRequest(str(exc)) from exc
    csa_sha = csa.sha256
    netting_sets = _parse_netting_sets(csa_root)
    balance_ref = consumer_xva.get("collateralBalancesFile")
    if balance_ref:
        _resolve_plain_input_reference(consumer_input, balance_ref, "consumer collateralBalancesFile")

    simulation_ref = producer_sim.get("simulationConfigFile", "")
    simulation_path = _resolve_plain_input_reference(producer_input, simulation_ref,
                                                      "producer simulationConfigFile")
    simulation_path, simulation_root, simulation_sha = _load_xml(simulation_path, "producer simulation XML")
    portfolio_ref = producer_setup.get("portfolioFile", "")
    portfolio_path = _resolve_plain_input_reference(producer_input, portfolio_ref,
                                                     "producer portfolioFile")
    portfolio_path, _, portfolio_sha = _load_xml(portfolio_path, "producer portfolio XML")
    market_source_files, unresolved_market_files = _resolve_market_source_files(
        producer_input, producer_setup, producer_sim,
    )

    source_base = _required_text(simulation_root, "./CrossAssetModel/DomesticCcy", "simulation domestic currency")
    consumer_base = consumer_xva.get("baseCurrency", "").upper()
    producer_base = producer_sim.get("baseCurrency", "").upper()
    if source_base != consumer_base or source_base != producer_base:
        raise UnsupportedOreCollateralRequest("producer model, producer simulation and consumer XVA currencies must match")
    if producer_setup.get("asofDate") != consumer_setup.get("asofDate"):
        raise UnsupportedOreCollateralRequest("source run dates differ")
    store_flows = _yes_no(producer_sim.get("storeFlows", ""), "producer simulation storeFlows")
    if not store_flows:
        raise UnsupportedOreCollateralRequest("producer simulation must store flows for the BothPay request")

    producer_output = _relative_output(producer_setup.get("outputPath", ""), "producer outputPath")
    consumer_output = _relative_output(consumer_setup.get("outputPath", ""), "consumer outputPath")
    producer_cube = _plain_filename(producer_sim.get("cubeFile", ""), "producer cubeFile")
    producer_scenario = _plain_filename(producer_sim.get("aggregationScenarioDataFileName", ""),
                                        "producer aggregationScenarioDataFileName")
    consumer_cube = _relative_output(consumer_xva.get("cubeFile", ""), "consumer xva cubeFile")
    consumer_scenario = _relative_output(consumer_xva.get("scenarioFile", ""), "consumer xva scenarioFile")
    expected_cube = _normalize_relative(consumer_output / consumer_cube)
    expected_scenario = _normalize_relative(consumer_output / consumer_scenario)
    producer_cube_path = _normalize_relative(producer_output / producer_cube)
    producer_scenario_path = _normalize_relative(producer_output / producer_scenario)
    if expected_cube != producer_cube_path or expected_scenario != producer_scenario_path:
        raise UnsupportedOreCollateralRequest(
            "consumer cube/scenario references do not resolve to the configured producer outputs")

    grid, discretization, scenario, calendars, sequence, seed, samples = _parse_simulation(simulation_root)
    if (grid != (290, "2W") or calendars != ("EUR", "USD", "GBP", "CHF")
            or discretization != "Exact" or scenario != "Simple"
            or seed != 42 or samples <= 0 or sequence != "SobolBrownianBridge"):
        raise UnsupportedOreCollateralRequest("producer simulation settings differ from the pinned MPOR source profile")

    pfe = _finite_parameter(consumer_xva, "quantile")
    if not 0.0 <= pfe <= 1.0:
        raise UnsupportedOreCollateralRequest("consumer XVA quantile must lie in [0, 1]")
    allocation = consumer_xva.get("allocationMethod", "")
    if allocation not in {"Marginal", "None"}:
        raise UnsupportedOreCollateralRequest("unsupported XVA allocationMethod")
    marginal_limit = _finite_parameter(consumer_xva, "marginalAllocationLimit")
    if marginal_limit < 0:
        raise UnsupportedOreCollateralRequest("marginalAllocationLimit must be non-negative")
    exposure_profiles = _yes_no(consumer_xva.get("exposureProfiles", ""), "exposureProfiles")
    exposure_by_trade = _yes_no(consumer_xva.get("exposureProfilesByTrade", ""), "exposureProfilesByTrade")
    if allocation == "Marginal" and not exposure_by_trade:
        raise UnsupportedOreCollateralRequest("Marginal allocation requires exposureProfilesByTrade=Y")

    lineage = SourceCubeLineage(
        producer_output_path=producer_output.as_posix(),
        consumer_output_path=consumer_output.as_posix(),
        producer_cube_file=producer_cube,
        producer_scenario_file=producer_scenario,
        consumer_cube_reference=consumer_xva["cubeFile"],
        consumer_scenario_reference=consumer_xva["scenarioFile"],
        expected_cube_artifact=producer_cube_path.as_posix(),
        expected_scenario_artifact=producer_scenario_path.as_posix(),
        producer_portfolio_file=portfolio_ref,
        producer_simulation_file=simulation_ref,
        producer_simulation_active=True,
        producer_store_flows=store_flows,
        producer_asof_date=producer_asof,
        producer_base_currency=source_base,
        simulation_grid_count=grid[0],
        simulation_grid_period=grid[1],
        simulation_discretization=discretization,
        simulation_scenario=scenario,
        simulation_calendar=calendars,
        simulation_sequence=sequence,
        simulation_seed=seed,
        simulation_samples=samples,
        source_sha256=tuple(sorted((
            ("consumer_ore_xml", consumer_sha),
            ("consumer_netting_xml", csa_sha),
            ("producer_ore_xml", producer_sha),
            ("producer_simulation_xml", simulation_sha),
            ("producer_portfolio_xml", portfolio_sha),
        ))),
        market_source_files=market_source_files,
        unresolved_market_files=unresolved_market_files,
    )
    prerequisites = [
        SourcePrerequisite("source_trade_cube_content", "configured_not_loaded",
                           lineage.expected_cube_artifact,
                           "XML binds the artifact path; cube bytes, header and ordered path IDs are not read here"),
        SourcePrerequisite("source_scenario_data_content", "configured_not_loaded",
                           lineage.expected_scenario_artifact,
                           "XML binds the artifact path; scenario headers and path identity are not read here"),
        SourcePrerequisite("source_run_lineage_verification", "not_verified",
                           "producer ore.xml -> consumer ore_mpor.xml",
                           "run IDs, cube provenance and scenario identity require generated-output metadata"),
        SourcePrerequisite(
            "market_source_lineage",
            "resolved" if lineage.market_source_lineage_sha256 is not None else "not_resolved",
            ", ".join(name for name, _ in lineage.unresolved_market_files)
            if lineage.unresolved_market_files else "producer market source files",
            "all declared market, fixing, curve, convention and pricing-engine inputs must be present and hashed",
        ),
        SourcePrerequisite("daily_netting_marks", "not_materialized",
                           f"simulation grid {grid[1]} / call frequency from netting XML",
                           "daily call values require the source's flat-forward expansion of its 2W cube"),
        SourcePrerequisite("pathwise_collateral_index", "not_in_xml",
                           ",".join(sorted({terms.remuneration_index for terms in netting_sets})),
                           "EUR-EONIA pathwise daily accrual values are not embedded in these XML files"),
        SourcePrerequisite("t0_netting_set_marks", "not_loaded",
                           "source trade cube at asofDate",
                           "initial VM requires each netting set's raw t0 mark; no balance file is enabled"),
        SourcePrerequisite("netting_set_horizon", "not_resolved",
                           lineage.producer_portfolio_file + " + source cube end date",
                           "account closure needs min(netting-set maturity, source cube last date)"),
    ]
    if allocation == "Marginal":
        prerequisites.append(SourcePrerequisite(
            "marginal_trade_default_npvs", "not_loaded", lineage.expected_cube_artifact,
            "marginal allocation needs source per-trade default-date values and netting-set totals",
        ))

    return OreSymmetricMporRequest(
        asof_date=consumer_asof,
        base_currency=source_base,
        calculation_type=calculation_type,
        requested_mpor_mode=requested_mpor_mode,
        resolved_mpor_mode=resolved_mpor_mode,
        mpor_mode_resolution=mpor_mode_resolution,
        requested_cashflow_mode=requested_mode,
        resolved_cashflow_mode=cashflow_mode,
        cashflow_mode_resolution=mode_resolution,
        pfe_quantile=pfe,
        allocation_method=allocation,
        marginal_allocation_limit=marginal_limit,
        exposure_profiles=exposure_profiles,
        exposure_profiles_by_trade=exposure_by_trade,
        cva_requested=_yes_no(consumer_xva.get("cva", ""), "cva"),
        dva_requested=_yes_no(consumer_xva.get("dva", ""), "dva"),
        fva_requested=_yes_no(consumer_xva.get("fva", ""), "fva"),
        collateral_balance_file=balance_ref,
        netting_sets=netting_sets,
        source_lineage=lineage,
        prerequisites=tuple(prerequisites),
    )


def _resolve_market_source_files(
    producer_input: Path,
    producer_setup: dict[str, str],
    producer_simulation: dict[str, str],
) -> tuple[tuple[tuple[str, str, str], ...], tuple[tuple[str, str], ...]]:
    """Hash declared market inputs when their configured files are present."""
    setup_sources = {f"Setup.{name}": value for name, value in producer_setup.items()}
    simulation_sources = {
        f"Analytics.simulation.{name}": value for name, value in producer_simulation.items()
    }
    configured_sources = {**setup_sources, **simulation_sources}
    references = [(name, configured_sources.get(name, "")) for name in SOURCE_MARKET_REFERENCE_KEYS]
    resolved: list[tuple[str, str, str]] = []
    unresolved: list[tuple[str, str]] = []
    for name, reference in references:
        if not reference:
            unresolved.append((name, reference))
            continue
        declared_path = Path(reference)
        source_path = (declared_path if declared_path.is_absolute()
                       else producer_input / declared_path)
        if source_path.is_symlink() or not source_path.is_file():
            unresolved.append((name, reference))
            continue
        digest = sha256()
        with source_path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        resolved.append((name, reference, digest.hexdigest()))
    return tuple(resolved), tuple(unresolved)


__all__ = [
    "resolve_ore_symmetric_mpor_request",
]
