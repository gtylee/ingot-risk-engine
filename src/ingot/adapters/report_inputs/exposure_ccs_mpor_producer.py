"""Bounded source CCS MPOR producer artifacts, before public CLI dispatch."""
from __future__ import annotations

from hashlib import sha256
import re
from xml.etree import ElementTree as ET

from ingot.adapters.report_inputs.exposure_ccs_xva_source import source_netting_contract
from ingot.adapters.report_inputs.exposure_ccs_xva_types import ExposureCCSXvaRun
from ingot.adapters.report_inputs.exposure_lgm_simulation_reports import stream_lgm_simulation_artifacts
from ingot.adapters.scenario_inputs.exposure_ccs_mpor_flows import build_ccs_mpor_flow_depths
from ingot.errors import UnsupportedInputError

_MAX_SIGNED_CELLS = 1_000_000


def stream_ccs_mpor_producer_artifacts(assembly, run: ExposureCCSXvaRun):
    """Emit the pair of source-owned transport results on existing exact paths.

    Does not perform credit/report dispatch or invent a closeout grid. This
    seam represents BothPay producer valuation; the resulting transport may
    be replayed by the separate saved-cube consumer with other payment modes.
    """
    if not isinstance(run, ExposureCCSXvaRun) or run.entrypoint != assembly.entrypoint:
        raise UnsupportedInputError("MPOR producer needs the source-bound CCS XVA run")
    sim = assembly.report_request.active_by_name.get("simulation")
    if sim is None or sim.parameter("storeFlows", "N") != "Y":
        raise UnsupportedInputError("MPOR producer requires explicit simulation storeFlows=Y")
    if any(sim.parameter(name, "N") != "N" for name in ("storeExerciseValues", "storeSensis")):
        raise UnsupportedInputError("MPOR producer does not support alternative stored depths")
    raw = assembly.simulation_source.path.read_bytes()
    parameters = ET.fromstring(raw).find("Parameters")
    if (parameters is None or parameters.find("CloseOutLag") is not None
            or parameters.findtext("MporMode", "ActualDate") != "ActualDate"
            or not re.fullmatch(r"[1-9]\d*,[1-9]\d*[DWMY]", parameters.findtext("Grid", ""))):
        raise UnsupportedInputError("MPOR producer requires an unpaired regular ActualDate grid")
    contract = source_netting_contract(assembly)
    if (len(contract.active_terms) != 1 or len(contract.counterparty_by_netting_set) != 1
            or contract.params.get("calculationType") != "Symmetric"
            or contract.params.get("fva", "N") != "N"
            or contract.params.get("fvaBorrowingCurve") or contract.params.get("fvaLendingCurve")
            or run.trade_book.trade_ids != contract.book.trade_ids
            or dict(run.source_sha256).get("nettingFile") != contract.sha256
            or set(run.active_exposure_by_netting_set) != set(contract.active_terms)):
        raise UnsupportedInputError("MPOR producer requires a single active Symmetric agreement without funding")
    terms, = contract.active_terms.values()
    cube = run.discounted_cube
    if (terms.currency != cube.currency or terms.margin_period_days != 14
            or terms.call_frequency != "1D" or terms.post_frequency != "1D"
            or any((terms.threshold_pay, terms.threshold_receive, terms.minimum_transfer_amount_pay,
                    terms.minimum_transfer_amount_receive, terms.independent_amount_held,
                    terms.remuneration_spread_pay, terms.remuneration_spread_receive))):
        raise UnsupportedInputError("MPOR producer requires the Daily 2W same-currency cash CSA scope")
    if 2 * len(cube.dates) * len(cube.path_ids) * len(cube.trade_ids) > _MAX_SIGNED_CELLS:
        raise UnsupportedInputError("MPOR producer cube exceeds the verified flow artifact size bound")
    depths = build_ccs_mpor_flow_depths(assembly, run.market_run, contract.book, cube)
    if sha256(contract.path.read_bytes()).hexdigest() != contract.sha256:
        raise UnsupportedInputError("MPOR producer netting source changed during generation")
    return stream_lgm_simulation_artifacts(
        run.market_run.generated_paths, run.market_run.pricing_market,
        cube, assembly, flow_depths=depths,
    )
