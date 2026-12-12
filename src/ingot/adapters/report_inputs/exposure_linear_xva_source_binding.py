"""Resolve source XML trade, netting and active-CSA bindings for linear XVA."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.report_inputs.exposure_fx_source import _source_fx_options
from ingot.adapters.report_inputs.exposure_fx_types import ExposureFxAdditionalResultsError
from ingot.adapters.report_inputs.exposure_linear_xva_controls import read_linear_xva_source_controls
from ingot.adapters.report_inputs.exposure_linear_active_csa import select_linear_active_terms
from ingot.adapters.report_inputs.exposure_xva_credit_roles import require_shared_sensitivity_credit
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import ExposureLinearCalibratedRun
from ingot.domain import RunRequest, ValuationContext
from ingot.errors import UnsupportedInputError

def _source_binding(source: ExposureLinearCalibratedRun, *, allow_sensitivity_base: bool = False,
                    allow_one_sided_funding: bool = False):
    assembly = source.assembly
    market = source.calibrated_run.pricing_market
    controls=read_linear_xva_source_controls(
        assembly.entrypoint, allow_sensitivity_base=allow_sensitivity_base,
        allow_one_sided_funding=allow_one_sided_funding)
    params=controls.params
    if params["baseCurrency"]!=market.measure_currency:
        raise UnsupportedInputError("source static credit base differs from calibrated measure")
    path,csa=controls.csa_path,controls.csa_active_flags
    portfolio = ET.fromstring(assembly.source_files["portfolioFile"].read_bytes())
    option_maturities = {}
    if "FxOption" in assembly.product_types:
        files = assembly.source_files
        option_request = RunRequest(
            ValuationContext(assembly.asof, market.measure_currency), (),
            assembly.entrypoint.parent, assembly.entrypoint.parent.parent / "Output",
            files["marketDataFile"], files["fixingDataFile"], files["curveConfigFile"],
            files["conventionsFile"], files["marketConfigFile"],
            assembly.roles["pricing"].selector.selected_configuration, {},
            source_files={"portfolioFile": files["portfolioFile"]},
        )
        try:
            options, _ = _source_fx_options(option_request)
        except ExposureFxAdditionalResultsError as exc:
            raise UnsupportedInputError(str(exc)) from exc
        option_maturities = {option.trade_id: option.maturity for option in options}
    bindings = {}
    expired = []
    asof = assembly.asof
    for trade in portfolio.findall("./Trade"):
        key = trade.get("id")
        cp = (trade.findtext("./Envelope/CounterParty") or "").strip()
        net = (trade.findtext("./Envelope/NettingSetId") or "").strip()
        if not key or not cp or not net or key in bindings or csa.get(net) not in {"false", "true"}:
            raise UnsupportedInputError("source static credit requires unique configured CSA trade binding")
        bindings[key] = (net, cp)
        # Keep an option live through its unresolved premium cashflow, using
        # the shared parsed contract's effective maturity rather than expiry.
        kind = (trade.findtext("./TradeType") or "").strip().casefold()
        if kind == "fxforward":
            maturity = date.fromisoformat(trade.findtext("./FxForwardData/ValueDate"))
        elif kind == "fxoption":
            maturity = option_maturities.get(key)
        else:
            maturity = None
        if maturity is not None and maturity <= asof:
            expired.append(key)
    cp_by_net = {}
    for net, cp in bindings.values():
        if cp_by_net.setdefault(net, cp) != cp:
            raise UnsupportedInputError("one static credit netting set cannot mix counterparties")
    if allow_sensitivity_base or "xvaSensitivity" in assembly.report_request.active_by_name:
        own = params.get("dvaName", "")
        obligors = {*cp_by_net.values(), *([own] if own else [])}
        require_shared_sensitivity_credit(assembly, obligors, analytic="xvaSensitivity")
    active_terms = select_linear_active_terms(
        assembly, controls, cp_by_net,
        closeout_grid=source.calibrated_run.generated_paths.closeout_grid,
        inactive_sensitivity_base=(allow_sensitivity_base and params.get("active") == "N"),
    )
    return params, bindings, tuple(expired), cp_by_net, path, controls.csa_digest, active_terms
