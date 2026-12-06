"""Source-bound MinimalSetup simulation and XVA request report contract."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET


def minimal_setup_analytic_report_contract(
    native_input: Path, *, diagnostic_dva_eur: float,
) -> dict[str, object]:
    """Describe exact requested simulation/XVA artifacts without claiming acceptance."""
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
    if set(active)!={"npv","cashflow","curves","simulation","xva"}:
        raise ValueError("MinimalSetup requested analytics differ from the pinned report contract")

    simulation=active["simulation"]
    xva=active["xva"]
    expected_simulation={
        "simulationConfigFile":"simulation.xml",
        "pricingEnginesFile":"../../Input/pricingengine.xml",
        "cubeFile":"cube.csv.gz",
        "aggregationScenarioDataFileName":"scenariodata.csv.gz",
        "baseCurrency":"EUR",
    }
    expected_xva={
        "csaFile":"netting.xml", "cubeFile":"cube.csv.gz",
        "scenarioFile":"scenariodata.csv.gz", "baseCurrency":"EUR",
        "exposureProfiles":"Y", "exposureProfilesByTrade":"Y",
        "cva":"Y", "dva":"N", "dvaName":"BANK", "fva":"N",
        "fvaBorrowingCurve":"BANK_EUR_BORROW", "fvaLendingCurve":"BANK_EUR_LEND",
        "colva":"N", "collateralFloor":"N", "quantile":"0.95",
        "calculationType":"Symmetric", "allocationMethod":"None",
        "marginalAllocationLimit":"1.0", "exerciseNextBreak":"N",
        "rawCubeOutputFile":"rawcube.csv", "netCubeOutputFile":"netcube.csv",
    }
    if (any(simulation.get(key)!=value for key,value in expected_simulation.items())
            or any(xva.get(key)!=value for key,value in expected_xva.items())):
        raise ValueError("MinimalSetup simulation/XVA parameters differ from the pinned contract")

    pathwise_reports={
        "rawcube.csv":"rawcube", "netcube.csv":"netcube",
        "exposure_nettingset_CPTY_A.csv":"exposure_nettingset",
        "exposure_trade_Swap_20y.csv":"exposure_trade", "xva.csv":"xva",
    }
    return {
        "schema":"ingot-minimal-setup-analytic-report-contract-v1",
        "requested_analytics":["simulation","xva"],
        "simulation":{
            "requested":True,
            "required_intermediate_artifacts":[
                simulation["cubeFile"],simulation["aggregationScenarioDataFileName"]],
            "emitted_intermediate_artifacts":[
                simulation["cubeFile"],simulation["aggregationScenarioDataFileName"]],
            "emitted_artifact_formats":{
                simulation["cubeFile"]:"ORE NPVCubeWithMetaData gzip",
                simulation["aggregationScenarioDataFileName"]:
                    "ORE AggregationScenarioData gzip",
            },
            "diagnostic_reports":{
                "rawcube.csv":"ORE XVA raw-cube report; not the simulation cubeFile",
                "netcube.csv":"ORE XVA net-cube report; not the simulation cubeFile",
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
