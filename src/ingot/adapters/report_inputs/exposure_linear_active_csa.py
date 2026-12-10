"""Source-bound active collateral selection on the shared linear portfolio cube."""
from __future__ import annotations

from hashlib import sha256
from xml.etree import ElementTree as ET

from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import (
    active_terms_from_source, _source_remuneration_ledger,
    build_active_csa_mpor_netting_result,
)
from ingot.collateral.active_adjustments import active_collateral_adjustments
from ingot.errors import UnsupportedInputError


def select_linear_active_terms(assembly, controls, counterparties, *, closeout_grid=None,
                               inactive_sensitivity_base=False):
    """Apply the bounded source CSA ledger to supported selected legal nets."""
    active = tuple(net for net in counterparties if controls.csa_active_flags[net] == "true")
    calculation_type=controls.params.get("calculationType", "Symmetric")
    if not active:
        if inactive_sensitivity_base and controls.params.get("active") == "N":
            return {}
        if (controls.params.get("mporCashFlowMode") == "BothPay"
                or calculation_type not in {"Symmetric", "NoLag"}):
            raise UnsupportedInputError("nondefault source XVA MPOR control requires selected active CSA")
        if calculation_type == "NoLag":
            raise UnsupportedInputError("active NoLag XVA requires at least one selected bilateral active CSA")
        return {}
    closeout_mpor = calculation_type == "NoLag"
    # Apply the same source contract as CCS. Own credit and named funding are
    # resolved by the shared static-credit and funding kernels below.
    params = dict(controls.params)
    current = ET.parse(assembly.entrypoint).getroot()
    nodes = current.findall("./Analytics/Analytic[@type='xva']/Parameter")
    current_params = {node.get("name"):(node.text or "").strip() for node in nodes}
    if len(current_params) != len(nodes) or current_params != params:
        raise UnsupportedInputError("active linear XVA request changed during source selection")
    if params.get("collateralBalancesFile"):
        raise UnsupportedInputError("active linear CSA does not support opening collateral balances")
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
    expected_mode="StickyDate" if closeout_mpor else "ActualDate"
    if closeout_grid is None:
        closeout_grid=getattr(assembly.simulation_source,"closeout_grid",None)
    if (parameters is None or parameters.findtext("MporMode", "ActualDate") != expected_mode
            or parameters.findtext("storeFlows", "N").strip().upper() != "N"
            or parameters.findtext("storeCreditStateNPVs", "0").strip() != "0"):
        raise UnsupportedInputError("active linear CSA rejects ActualDate depth-one closeout; it requires source StickyDate closeout mode or supported ActualDate default mode, no stored flows, and zero credit-state depth")
    if closeout_mpor and (closeout_grid is None or closeout_grid.lag.amount <= 0):
        raise UnsupportedInputError("active NoLag XVA requires a positive source StickyDate closeout lag")
    if closeout_mpor:
        pairs=closeout_grid.valuation_to_close_out
        if (len({default for default,_ in pairs})!=len(pairs)
                or len({closeout for _,closeout in pairs})!=len(pairs)
                or any(closeout<=default for default,closeout in pairs)):
            raise UnsupportedInputError("StickyDate closeout dates must be unique and after each default date")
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
                                   credit_by_net, maturities, *, quantile, calculation_type="Symmetric",
                                   numeraires, closeout_cube=None):
    """Collateralize already-netted native stored marks once per agreement."""
    if not terms:
        return {}, {}
    history = load_exposure_fixings(assembly)
    hashes = tuple(sorted(assembly.source_sha256.items()))
    result = {}
    adjustments = {}
    for net, term in terms.items():
        ledger = _source_remuneration_ledger(market, term, historical_fixings=history,
                                              asof=assembly.asof, source_hashes=hashes,
                                              update_dates=stored.dates)
        active = build_active_csa_mpor_netting_result(
            stored, assignments, term, ledger, credit_by_net[net],
            maturity=maturities[net], quantile=quantile, calculation_type=calculation_type,
            closeout_cube=closeout_cube).exposure
        result[net] = active
        # Match ORE NettedExposureCalculator: signed collateral spread and CSA
        # index floor are integrated pathwise on the simulation date intervals.
        adjustments[net] = active_collateral_adjustments(active, term, ledger, numeraires)
    return result, adjustments
