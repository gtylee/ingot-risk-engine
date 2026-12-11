"""Source-bound Symmetric MPOR collateral and CVA over the predecessor portfolio."""
from __future__ import annotations

from ingot.adapters.product_inputs.ore_term_swaps import compile_ore_term_swap_portfolio

from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
import json

from ingot.adapters.scenario_inputs.ore_mpor_predecessor import OreMporPredecessorRun
from ingot.adapters.scenario_inputs.ore_mpor_remuneration import (
    build_ore_mpor_remuneration_fixing_ledger,
)
from ingot.adapters.scenario_inputs.ore_mpor_swaps import (
    build_ore_mpor_predecessor_cubes,
)
from ingot.adapters.scenario_inputs.ore_mpor_symmetric import (
    OreSymmetricDefaultExposure, ore_symmetric_default_exposure,
)
from ingot.errors import UnsupportedInputError
from ingot.exposure import NettingAssignments
from ingot.exposure.closeout import (
    CloseoutCreditAdjustment, DeflatedCloseoutPaths, DefaultProbabilityIncrements,
    integrate_closeout_credit,
)
from ingot.adapters.scenario_inputs.ore_mpor_credit import (
    OreSourceHazardCurve, build_ore_mpor_source_hazard_curve,
)
from ingot.adapters.scenario_inputs.ore_mpor_artifact import (
    OreMporArtifactLineage, OreMporPredecessorCubes,
)


_UNSUPPORTED_ANALYTICS = (
    "DVA", "FVA", "COLVA", "trade marginal allocation",
    "trade Basel exposure report",
)


@dataclass(frozen=True, slots=True)
class OreMporPredecessorXva:
    """Netting-set native Symmetric CVA with full observed-date coverage."""

    netting_set_id: str
    currency: str
    adjustment: CloseoutCreditAdjustment
    exposure: OreSymmetricDefaultExposure
    credit_curve: OreSourceHazardCurve
    path_count: int
    stream_algorithm: str
    stream_seed: int
    factor_order: tuple[str, ...]
    unsupported_factor_families: tuple[str, ...]
    source_sha256: tuple[tuple[str, str], ...]
    source_provenance_sha256: str
    artifact_sha256: str
    configuration_sha256: str
    generated_horizon_end: date
    last_supported_valuation_date: date
    omitted_terminal_events: tuple[tuple[date, date], ...]
    unsupported_analytics: tuple[str, ...]
    terminal_default_intervals_omitted: int
    scope: str = "source-bound Symmetric lagged collateral; netting-set CVA diagnostic"
    native_comparison: str = "independent native comparison required; no native inputs consumed"

    def __post_init__(self) -> None:
        if (not isinstance(self.adjustment, CloseoutCreditAdjustment)
                or not isinstance(self.exposure, OreSymmetricDefaultExposure)
                or self.exposure.identity != self.adjustment.identity
                or self.exposure.netting_set != self.netting_set_id
                or self.adjustment.netting_set != self.netting_set_id
                or self.adjustment.default_dates != self.exposure.default_dates
                or self.adjustment.closeout_dates != self.exposure.default_dates
                or self.path_count != len(self.exposure.identity.path_ids)
                or not self.stream_algorithm or type(self.stream_seed) is not int
                or self.stream_seed < 0 or not self.factor_order
                or self.unsupported_factor_families
                or self.omitted_terminal_events or self.terminal_default_intervals_omitted != 0
                or self.generated_horizon_end != self.last_supported_valuation_date
                or self.generated_horizon_end != self.exposure.default_dates[-1]
                or tuple(self.unsupported_analytics) != _UNSUPPORTED_ANALYTICS):
            raise ValueError("MPOR XVA must retain every default event and the source convention")
        hashes = tuple(self.source_sha256)
        if (len({key for key, _ in hashes}) != len(hashes) or not hashes
                or any(len(value) != 64 for _, value in hashes)):
            raise ValueError("MPOR XVA result requires unique source SHA-256 identities")
        if (any(len(value) != 64 for value in (self.source_provenance_sha256,
                                              self.artifact_sha256, self.configuration_sha256))
                or self.adjustment.currency != self.currency.upper()):
            raise ValueError("MPOR XVA result source digest or scenario currency is invalid")
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "source_sha256", hashes)


def build_ore_mpor_predecessor_xva(
    run: OreMporPredecessorRun, *, netting_set_id: str,
    cubes: OreMporPredecessorCubes | None = None,
) -> OreMporPredecessorXva:
    """Use the configured Symmetric native default-cube / delayed-VM method.

    The distinct general economic closeout kernel applies actual future marks,
    gap cashflows and numeraire at closeout. That is not the configured ORE
    Symmetric method. This route consumes already-deflated stored default marks
    exactly once and keeps all source default dates, including the terminal one.
    """
    if not isinstance(run, OreMporPredecessorRun):
        raise TypeError("source-calibrated ORE MPOR predecessor run is required")
    run.assert_sources_unchanged()
    request = run.request
    if not request.cva_requested:
        raise UnsupportedInputError("selected source XVA configuration does not request CVA")
    # This function supplies the source collateralized exposure path. The
    # enclosing report adapter computes DVA/FVA from its separately resolved
    # named credit and funding curves, so their request flags do not change
    # the collateral path or its lineage.
    if (request.calculation_type != "Symmetric" or request.resolved_mpor_mode != "ActualDate"
            or request.resolved_cashflow_mode != "BothPay"):
        raise UnsupportedInputError("native MPOR diagnostic requires source Symmetric, ActualDate and BothPay")
    if request.collateral_balance_file is not None:
        raise UnsupportedInputError("configured opening collateral balances are not loaded by this diagnostic")
    terms = request.netting_set(netting_set_id)
    if not terms.active or not terms.bilateral:
        raise UnsupportedInputError("only active bilateral same-currency source CSA is supported")
    curves = cubes if cubes is not None else build_ore_mpor_predecessor_cubes(run)
    identity = run.generated.scenarios.identity
    if not isinstance(curves, OreMporPredecessorCubes):
        raise TypeError("typed source-bound predecessor cubes are required")
    if not isinstance(curves.lineage, OreMporArtifactLineage):
        raise UnsupportedInputError("source predecessor cubes lack a versioned artifact lineage")
    try:
        curves.lineage.assert_compatible(run, curves)
    except (TypeError, ValueError) as exc:
        raise UnsupportedInputError(
            "source predecessor cube artifact does not match consumer source/configuration") from exc
    assignments = NettingAssignments(tuple(trade for trade, _ in curves.assignments),
                                     tuple(net for _, net in curves.assignments))
    if netting_set_id not in assignments.netting_sets:
        raise UnsupportedInputError(f"source portfolio has no trades assigned to {netting_set_id!r}")
    selected = {trade for trade, net in curves.assignments if net == netting_set_id}
    portfolio = compile_ore_term_swap_portfolio(run.source_files["portfolioFile"],
                                          run.source_files["fixingDataFile"], run.source.asof,
                                         conventions_file=run.source_files["conventionsFile"],
        ignore_source_break_actions=True)
    maturity = max(flow.pay_date for flow in portfolio.cashflows if flow.trade_id in selected)
    remuneration = build_ore_mpor_remuneration_fixing_ledger(run, netting_set_id=netting_set_id)
    exposure = ore_symmetric_default_exposure(
        curves.grid_deflated, assignments, terms, remuneration,
        maturity=maturity, quantile=request.pfe_quantile,
    )
    dates = exposure.default_dates
    source_curve = build_ore_mpor_source_hazard_curve(run, netting_set_id)
    cp_survival = tuple(source_curve.survival(day) for day in (run.source.asof, *dates))
    cp = DefaultProbabilityIncrements(dates, tuple(a-b for a,b in zip(cp_survival, cp_survival[1:])),
                                      netting_set_id, "counterparty", identity)
    own = DefaultProbabilityIncrements(dates, (0.0,) * len(dates),
                                       "DVA_DISABLED_NO_OWN_CURVE", "own", identity)
    # Observed default dates are the valuation/deflation dates in the legacy
    # method. No closeout at a fabricated t+MPOR date and no second deflation.
    paths = DeflatedCloseoutPaths(
        dates, dates, dates, exposure.stored_exposure, terms.currency,
        netting_set_id, "ore-symmetric-both-pay-no-gap-ledger", (),
        "ore-symmetric-stored-default-both-pay-v1", tuple(() for _ in dates),
        identity, cp, own,
    )
    adjustment = replace(integrate_closeout_credit(paths, counterparty_recovery=source_curve.recovery,
                                                    own_recovery=0.0),
                         credit_provenance=f"source-hazard:{source_curve.curve_reference}:"
                                           f"{source_curve.source_digest};DVA=disabled")
    source_hashes = tuple(sorted(run.source_sha256))
    source_digest = sha256(json.dumps(source_hashes).encode()).hexdigest()
    run.assert_sources_unchanged()
    return OreMporPredecessorXva(
        netting_set_id, terms.currency, adjustment, exposure, source_curve,
        len(identity.path_ids), run.generated.stream_algorithm,
        run.generated.stream_seed, run.source_factor_order,
        run.unsupported_factor_families, source_hashes, source_digest,
        curves.lineage.artifact_sha256, curves.lineage.configuration_sha256,
        dates[-1], dates[-1], (), _UNSUPPORTED_ANALYTICS, 0,
    )


__all__ = ["OreMporPredecessorXva", "build_ore_mpor_predecessor_xva"]
