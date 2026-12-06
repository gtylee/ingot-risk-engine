"""Source-bound MinimalSetup simulation and XVA request report contract."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET
from ingot.adapters.minimal_setup_request import MinimalSetupRequest


def minimal_setup_analytic_report_contract(
    native_input: Path | MinimalSetupRequest, *, diagnostic_dva_eur: float,
) -> dict[str, object]:
    """Describe exact requested simulation/XVA artifacts without claiming acceptance."""
    if isinstance(native_input, MinimalSetupRequest):
        native_input.validate_source_files()
        root = ET.fromstring(native_input.ore_file.read_bytes())
    else:
        root=ET.parse(Path(native_input)/"ore.xml").getroot()
    active={}
    for analytic in root.findall("./Analytics/Analytic"):
        params={node.get("name", ""): (node.text or "").strip()
                for node in analytic.findall("./Parameter")}
        if params.get("active", "N").upper()=="Y":
            kind=analytic.get("type", "").strip()
            if not kind or kind in active:
                raise ValueError("MinimalSetup analytic report contract has duplicate/empty analytic")
            active[kind]=params
    deterministic={"npv","cashflow","curves"}
    if (not deterministic.issubset(active)
            or set(active) not in (deterministic, deterministic|{"simulation","xva"})
            or (("simulation" in active) != ("xva" in active))):
        raise ValueError("MinimalSetup requested analytics are outside the supported report contract")

    if "simulation" not in active:
        return {
            "schema":"ingot-minimal-setup-analytic-report-contract-v1",
            "requested_analytics":list(active),
            "simulation":{"requested":False,"emitted_intermediate_artifacts":[],
                          "status":"NOT_REQUESTED"},
            "xva":{"requested":False,"requested_reports":[],
                  "native_numerical_acceptance":"NOT_APPLICABLE",
                  "status":"NOT_REQUESTED"},
            "full_requested_analytics_acceptance":"ACHIEVED_FOR_SUPPORTED_DETERMINISTIC_REPORTS",
        }

    simulation=active["simulation"]
    xva=active["xva"]
    expected_simulation={"baseCurrency":"EUR"}
    expected_xva={
        "baseCurrency":"EUR",
        "exposureProfiles":"Y", "exposureProfilesByTrade":"Y",
        "cva":"Y", "dva":"N", "dvaName":"BANK", "fva":"N",
        "fvaBorrowingCurve":"BANK_EUR_BORROW", "fvaLendingCurve":"BANK_EUR_LEND",
        "colva":"N", "collateralFloor":"N", "quantile":"0.95",
        "calculationType":"Symmetric", "allocationMethod":"None",
        "marginalAllocationLimit":"1.0", "exerciseNextBreak":"N",
    }
    if (any(simulation.get(key)!=value for key,value in expected_simulation.items())
            or any(xva.get(key)!=value for key,value in expected_xva.items())):
        raise ValueError("MinimalSetup simulation/XVA parameters differ from the pinned contract")
    expected_simulation_keys={"active","simulationConfigFile","pricingEnginesFile",
                              "baseCurrency","cubeFile","aggregationScenarioDataFileName"}
    expected_xva_keys=set(expected_xva)|{"active","csaFile","cubeFile","scenarioFile",
                                         "rawCubeOutputFile","netCubeOutputFile"}
    if set(simulation)!=expected_simulation_keys or set(xva)!=expected_xva_keys:
        raise ValueError("unsupported MinimalSetup simulation/XVA fields")
    cube_file=simulation["cubeFile"]
    scenario_file=simulation["aggregationScenarioDataFileName"]
    if (xva.get("cubeFile")!=cube_file or xva.get("scenarioFile")!=scenario_file
            or any(not value or "/" in value or "\\" in value for value in
                   (cube_file,scenario_file,xva["rawCubeOutputFile"],xva["netCubeOutputFile"]))):
        raise ValueError("MinimalSetup simulation and XVA file references differ")

    pathwise_reports={
        xva["rawCubeOutputFile"]:"rawcube", xva["netCubeOutputFile"]:"netcube",
        "exposure_nettingset_CPTY_A.csv":"exposure_nettingset",
        "exposure_trade_Swap_20y.csv":"exposure_trade", "xva.csv":"xva",
    }
    return {
        "schema":"ingot-minimal-setup-analytic-report-contract-v1",
        "requested_analytics":list(active),
        "simulation":{
            "requested":True,
            "required_intermediate_artifacts":[
                cube_file,scenario_file],
            "emitted_intermediate_artifacts":[
                cube_file,scenario_file],
            "emitted_artifact_formats":{
                cube_file:"ORE NPVCubeWithMetaData gzip",
                scenario_file:
                    "ORE AggregationScenarioData gzip",
            },
            "diagnostic_reports":{
                xva["rawCubeOutputFile"]:"ORE XVA raw-cube report; not the simulation cubeFile",
                xva["netCubeOutputFile"]:"ORE XVA net-cube report; not the simulation cubeFile",
            },
            "status":"SOURCE_FORMAT_EMITTED_NATIVE_COMPARISON_PENDING",
            "native_numerical_acceptance":"NOT_RUN",
        },
        "xva":{
            "requested":True,
            "requested_components":{
                "CVA":xva["cva"]=="Y",
                "DVA":xva["dva"]=="Y",
                "FVA":xva["fva"]=="Y",
                "COLVA":xva["colva"]=="Y",
                "exposureProfiles":xva["exposureProfiles"]=="Y",
                "exposureProfilesByTrade":xva["exposureProfilesByTrade"]=="Y",
                "rawCube":bool(xva.get("rawCubeOutputFile")),
                "netCube":bool(xva.get("netCubeOutputFile")),
            },
            "requested_reports":list(pathwise_reports),
            "report_schemas":pathwise_reports,
            "reported_but_not_requested_components":{
                "DVA":{
                    "request_parameter":"dva", "requested":False,
                    "report_column":"DVA", "classification":"DIAGNOSTIC_ONLY",
                    "value_eur":float(diagnostic_dva_eur),
                    "included_in_requested_acceptance":False,
                },
            },
            "structural_contract":"DECLARED; checked by the raw-only report validator",
            "internal_consistency_contract":"source binding, schemas, row keys, and linked numeric reports",
            "native_numerical_acceptance":"NOT_RUN",
            "status":"DIAGNOSTIC_ONLY_PENDING_NATIVE_COMPARISON",
        },
        "full_requested_analytics_acceptance":"NOT_ACHIEVED",
    }
