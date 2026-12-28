"""Bounded source CCS MPOR generation and producer transport adapters."""
from __future__ import annotations

from hashlib import sha256
import re
from xml.etree import ElementTree as ET

from ingot.adapters.report_inputs.exposure_ccs_xva_types import ExposureCCSXvaRun
from ingot.adapters.report_inputs.exposure_lgm_simulation_reports import stream_lgm_simulation_artifacts
from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import build_ccs_mpor_flow_depths
from ingot.errors import UnsupportedInputError

_MAX_SIGNED_CELLS = 1_000_000
_SIMULATION = frozenset({
    "active", "simulationConfigFile", "pricingEnginesFile", "baseCurrency", "observationModel",
    "cubeFile", "aggregationScenarioDataFileName", "storeFlows",
})
_XVA = frozenset({
    "active", "useXvaRunner", "csaFile", "cubeFile", "scenarioFile", "baseCurrency",
    "exposureProfiles", "exposureProfilesByTrade", "cva", "dva", "dvaName", "fva",
    "quantile", "rawCubeOutputFile", "netCubeOutputFile", "calculationType", "MporMode",
    "mporCashFlowMode", "cvaSensi", "allocationMethod",
})


def build_ccs_mpor_producer_depths(assembly, contract, market_run, cube):
    """Generate signed depths only within the source-proven ordinary scope."""
    sim = assembly.report_request.active_by_name.get("simulation")
    if sim is None or sim.parameter("storeFlows", "N") != "Y" or not sim.parameter("cubeFile"):
        raise UnsupportedInputError("MPOR producer requires simulation storeFlows=Y and cubeFile")
    if (contract.params.get("mporCashFlowMode", "BothPay") not in
            {"BothPay", "NonePay", "WePay", "TheyPay"}
            or contract.params.get("MporMode", "ActualDate") != "ActualDate"
            or contract.params.get("useXvaRunner", "N") != "N"
            or contract.params.get("dva", "N") != ("Y" if contract.params.get("dvaName") else "N")):
        raise UnsupportedInputError("unsupported ordinary CCS MPOR controls")
    extras = (sim.parameters.keys() - _SIMULATION) | (contract.params.keys() - _XVA)
    if extras:
        raise UnsupportedInputError(f"unsupported ordinary CCS MPOR parameters: {', '.join(sorted(extras))}")
    if (sim.parameter("baseCurrency") != cube.currency
            or contract.params.get("allocationMethod", "None") != "None"):
        raise UnsupportedInputError("MPOR producer requires one reporting measure and no exposure allocation")
    raw = assembly.simulation_source.path.read_bytes()
    parameters = ET.fromstring(raw).find("Parameters")
    if (parameters is None or parameters.find("CloseOutLag") is not None
            or parameters.findtext("MporMode", "ActualDate") != "ActualDate"
            or not re.fullmatch(r"[1-9]\d*,[1-9]\d*[DWMY]", parameters.findtext("Grid", ""))):
        raise UnsupportedInputError("MPOR producer requires an unpaired regular ActualDate grid")
    if (len(contract.active_terms) != 1 or len(contract.counterparty_by_netting_set) != 1
            or contract.params.get("calculationType") != "Symmetric"
            or contract.params.get("fva", "N") != "N"
            or contract.params.get("fvaBorrowingCurve") or contract.params.get("fvaLendingCurve")
            or cube.trade_ids != contract.book.trade_ids):
        raise UnsupportedInputError("MPOR producer requires a single active Symmetric agreement without funding")
    terms, = contract.active_terms.values()
    if (terms.currency != cube.currency or terms.margin_period_days != 14
            or terms.call_frequency != "1D" or terms.post_frequency != "1D"
            or any((terms.threshold_pay, terms.threshold_receive, terms.minimum_transfer_amount_pay,
                    terms.minimum_transfer_amount_receive, terms.independent_amount_held,
                    terms.remuneration_spread_pay, terms.remuneration_spread_receive))):
        raise UnsupportedInputError("MPOR producer requires the Daily 2W same-currency cash CSA scope")
    if 2 * len(cube.dates) * len(cube.path_ids) * len(cube.trade_ids) > _MAX_SIGNED_CELLS:
        raise UnsupportedInputError("MPOR producer cube exceeds the verified flow artifact size bound")
    depths = build_ccs_mpor_flow_depths(assembly, market_run, contract.book, cube)
    if sha256(contract.path.read_bytes()).hexdigest() != contract.sha256:
        raise UnsupportedInputError("MPOR producer netting source changed during generation")
    return depths


def stream_ccs_mpor_producer_artifacts(assembly, run: ExposureCCSXvaRun):
    """Emit source-owned transports without regenerating simulation paths or flows."""
    if (not isinstance(run, ExposureCCSXvaRun) or run.entrypoint != assembly.entrypoint
            or run.mpor_flow_depths is None):
        raise UnsupportedInputError("MPOR producer needs the source-bound CCS XVA run and flows")
    return stream_lgm_simulation_artifacts(
        run.market_run.generated_paths, run.market_run.pricing_market,
        run.discounted_cube, assembly, flow_depths=run.mpor_flow_depths,
    )
