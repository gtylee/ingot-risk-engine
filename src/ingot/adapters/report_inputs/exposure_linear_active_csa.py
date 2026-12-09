"""Source-bound active collateral selection on the shared linear portfolio cube."""
from __future__ import annotations

from hashlib import sha256
from xml.etree import ElementTree as ET

from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import (
    _ore_params, active_terms_from_source, _source_remuneration_ledger,
    build_active_csa_mpor_netting_result,
)
from ingot.errors import UnsupportedInputError


def select_linear_active_terms(assembly, controls, counterparties):
    """Apply the existing bounded Symmetric ledger only to selected legal nets."""
    active = tuple(net for net in counterparties if controls.csa_active_flags[net] == "true")
    if not active:
        if (controls.params.get("mporCashFlowMode") == "BothPay"
                or controls.params.get("calculationType", "Symmetric") != "Symmetric"):
            raise UnsupportedInputError("nondefault source XVA MPOR control requires selected active CSA")
        return {}
    # Apply the same active source contract as CCS. Named funding or own
    # credit cannot silently become zero in this CVA-only diagnostic route.
    _root, params = _ore_params(assembly.entrypoint)
    if params != dict(controls.params):
        raise UnsupportedInputError("active linear XVA request changed during source selection")
    if params.get("dva", "N") != "N" or any(params.get(name) for name in (
            "dvaName", "fvaBorrowingCurve", "fvaLendingCurve")):
        raise UnsupportedInputError("active linear CSA diagnostic represents CVA only")
    if controls.csa_path.is_symlink() or not controls.csa_path.is_file():
        raise UnsupportedInputError("selected active linear CSA must remain a regular source file")
    raw = controls.csa_path.read_bytes()
    if sha256(raw).hexdigest() != controls.csa_digest:
        raise UnsupportedInputError("active linear CSA source changed during selection")
    terms = {net: active_terms_from_source(raw, net) for net in active}
    sim_raw = assembly.source_files["simulationFile"].read_bytes()
    if sha256(sim_raw).hexdigest() != assembly.simulation_source.source_sha256:
        raise UnsupportedInputError("active linear CSA simulation source changed during selection")
    simulation = ET.fromstring(sim_raw)
    parameters = simulation.find("Parameters")
    if (parameters is None or parameters.findtext("MporMode", "ActualDate") != "ActualDate"
            or parameters.findtext("storeFlows", "N").strip().upper() != "N"
            or parameters.findtext("storeCreditStateNPVs", "0").strip() != "0"):
        raise UnsupportedInputError("active linear CSA requires source ActualDate depth-one stored marks")
    indices = {(node.text or "").strip() for node in simulation.findall(".//AggregationScenarioDataIndices/Index")}
    currencies = {(node.text or "").strip() for node in simulation.findall(".//AggregationScenarioDataCurrencies/Currency")}
    for term in terms.values():
        if (not term.active or not term.bilateral or term.independent_amount_type != "FIXED"
                or term.eligible_collateral_currencies != (term.currency,)):
            raise UnsupportedInputError("active linear CSA requires bilateral fixed-amount cash collateral")
        if (term.remuneration_index not in indices
                or (term.currency != assembly.report_request.base_currency and term.currency not in currencies)):
            raise UnsupportedInputError("source aggregation is missing the selected CSA index or FX")
    return terms


def build_linear_active_exposures(assembly, market, stored, assignments, terms,
                                   credit_by_net, maturities, *, quantile, calculation_type="Symmetric"):
    """Collateralize already-netted native stored marks once per agreement."""
    if not terms:
        return {}
    history = load_exposure_fixings(assembly)
    hashes = tuple(sorted(assembly.source_sha256.items()))
    result = {}
    for net, term in terms.items():
        ledger = _source_remuneration_ledger(market, term, historical_fixings=history,
                                              asof=assembly.asof, source_hashes=hashes)
        result[net] = build_active_csa_mpor_netting_result(
            stored, assignments, term, ledger, credit_by_net[net],
            maturity=maturities[net], quantile=quantile, calculation_type=calculation_type).exposure
    return result
