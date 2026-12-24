"""Build configured factors from a selected market without trade re-pricing."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from ingot.adapters.market_inputs.inventory_sources import InventorySources
from ingot.adapters.risk_inputs.ore_sensitivity_curve_selection import ORESensitivityCurveSelection

from ingot.adapters.risk_inputs.market_risk_equity_vol_inventory import build_configured_equity_volatility_inventory
from ingot.adapters.risk_inputs.market_risk_optionlet_inventory import build_configured_optionlet_inventory
from ingot.adapters.risk_inputs.market_risk_rates_fx_inventory import build_market_risk_rates_fx_inventory
from ingot.adapters.risk_inputs.market_risk_inflation_inventory import build_configured_inflation_inventory
from ingot.adapters.risk_inputs.market_risk_equity_spot_inventory import build_configured_equity_spot_inventory
from ingot.adapters.risk_inputs.market_risk_credit_inventory import build_configured_credit_inventory
from ingot.adapters.risk_inputs.market_risk_fx_vol_inventory import build_configured_fx_vol_inventory
from ingot.adapters.risk_inputs.market_risk_security_spread_inventory import build_configured_security_spread_inventory
from ingot.adapters.risk_inputs.market_risk_credit_vol_inventory import (
    build_configured_base_correlation_inventory, build_configured_cds_vol_inventory,
)
from ingot.adapters.risk_inputs.market_risk_swaption_inventory import build_configured_swaption_inventory
from ingot.reports.native_market_risk import NativeRiskFactorState, render_native_risk_factor_states
from ingot.sensitivity.types import UnsupportedSensitivityError


_WORKER_BOOTSTRAP = """\
from pathlib import Path
import sys
root = Path(sys.argv.pop(1)).resolve(strict=True)
sys.path.insert(0, str(root))
from ingot.adapters.report_inputs import market_risk_configured_inventory_worker as worker
if Path(worker.__file__).resolve().parents[3] != root:
    raise SystemExit("worker package origin does not match the parent package")
raise SystemExit(worker.main(sys.argv[1:]))
"""


def _render_configured_factor_inventory(
    source: Path, *, allow_separate_sensitivity_engine: bool = False,
    require_selected_sources: bool = False,
    curve_selection: ORESensitivityCurveSelection | None = None,
) -> str:
    """Build factor metadata from selected market, sensitivity, and quote sources."""
    source = Path(source).resolve()
    sources = InventorySources()
    equity_volatility = build_configured_equity_volatility_inventory(source, sources=sources)
    optionlet = build_configured_optionlet_inventory(source, sources=sources)
    inflation = build_configured_inflation_inventory(source, curve_selection=curve_selection)
    equity_spot = build_configured_equity_spot_inventory(source, sources=sources)
    credit = build_configured_credit_inventory(
        source, allow_separate_sensitivity_engine=allow_separate_sensitivity_engine)
    swaptions = build_configured_swaption_inventory(source)
    rates = build_market_risk_rates_fx_inventory(
        source, trade_ids=(), market_only_par=True, sources=sources,
        curve_selection=curve_selection)
    fx_vol = build_configured_fx_vol_inventory(
        source, trade_ids=(), market_only_par=True)
    security = build_configured_security_spread_inventory(
        source, trade_ids=(), market_only_par=True, sources=sources)
    cds_vol = build_configured_cds_vol_inventory(
        source, trade_ids=(), market_only_par=True, sources=sources)
    base_corr = build_configured_base_correlation_inventory(
        source, trade_ids=(), market_only_par=True, sources=sources)

    if require_selected_sources:
        unresolved = tuple(
            f"{family}/{factor}"
            for family, inventory in (
                ("rates/FX", rates), ("inflation", inflation), ("credit", credit),
                ("FX volatility", fx_vol), ("security spread", security),
                ("CDS volatility", cds_vol), ("base correlation", base_corr),
            )
            for factor in inventory.omitted_factors
        )
        unresolved += tuple(
            f"equity spot/{factor}" for factor in equity_spot.unresolved_selected_factors
        )
        if unresolved:
            raise UnsupportedSensitivityError(
                "configured factor inventory has unresolved selected sources: "
                + ", ".join(unresolved))

    sources.require_current()

    states: list[NativeRiskFactorState] = []
    for inventory in (rates.entries, inflation.entries, equity_spot.entries, credit.entries):
        states.extend(NativeRiskFactorState(x.shift, x.base_value, x.shift_size,
                                            x.base_value, x.shift_size) for x in inventory)
    states.extend(NativeRiskFactorState(
        x.shift, x.base_value, x.shift_size,
        x.reported_base if x.reported_base is not None else x.base_value,
        x.reported_shift if x.reported_shift is not None else x.shift_size,
        reported_factor="na" if x.shift.key.coordinate_value("simulation_node") is not None else None)
        for x in optionlet)
    states.extend(NativeRiskFactorState(x.shift, x.base_value, x.shift_size, x.base_value, x.shift_size)
                  for x in equity_volatility)
    states.extend(NativeRiskFactorState(x.shift, x.base_value, x.actual_shift,
                                        x.reported_base, x.reported_shift) for x in fx_vol.entries)
    for inventory in (security, cds_vol, base_corr):
        entries = inventory.entries
        states.extend(NativeRiskFactorState(x.shift, x.base_value, x.shift_size,
                                            x.base_value, x.shift_size) for x in entries)
    states.extend(NativeRiskFactorState(*row) for row in swaptions)
    if len({row.shift.key for row in states}) != len(states):
        raise ValueError("configured sensitivity inventory contains duplicate configured keys")
    return render_native_risk_factor_states(tuple(states))


def render_configured_factor_inventory(
    source: Path, *, allow_separate_sensitivity_engine: bool = False,
    require_selected_sources: bool = False,
    curve_selection: ORESensitivityCurveSelection | None = None,
) -> str:
    """Render configured factors in a fresh process to contain QuantLib histories.

    QuantLib's IndexManager is process-global and does not expose per-name
    history deletion. Optionlet stripping can create histories even when no
    fixing is supplied. A small report-only worker keeps those builder effects
    out of the caller's valuation process, including on an error path.
    """
    source = Path(source).resolve()
    package_root = Path(__file__).resolve().parents[3]
    selection_payload = ""
    if curve_selection is not None:
        if not isinstance(curve_selection, ORESensitivityCurveSelection):
            raise UnsupportedSensitivityError("configured inventory needs a typed curve selection")
        selection_payload = (
            f"{curve_selection.source_sha256}|{curve_selection.interpolation}|"
            f"{curve_selection.extrapolation}|{curve_selection.linear_zero_policy.value}"
        )
    command = [
        sys.executable, "-P", "-c", _WORKER_BOOTSTRAP, str(package_root),
        str(source), "1" if allow_separate_sensitivity_engine else "0",
        "1" if require_selected_sources else "0", str(package_root), selection_payload,
    ]
    try:
        # The constant bootstrap inserts this already-imported package root as
        # data, before any ambient path can select a different ``ingot``. -P
        # also prevents implicit cwd/script-directory imports; dependencies
        # and the caller's process environment remain intact.
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise UnsupportedSensitivityError(
            f"configured inventory worker could not complete: {exc}") from exc
    if result.returncode != 0:
        detail = next((line.strip() for line in reversed(result.stderr.splitlines()) if line.strip()),
                      "worker returned no diagnostic")
        raise UnsupportedSensitivityError(f"configured inventory worker failed: {detail}")
    if not result.stdout:
        raise UnsupportedSensitivityError("configured inventory worker returned an empty report")
    return result.stdout
