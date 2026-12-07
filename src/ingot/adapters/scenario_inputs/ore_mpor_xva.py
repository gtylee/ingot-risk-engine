"""Source-bound MPOR closeout and CVA over the predecessor swap portfolio."""
from __future__ import annotations

from dataclasses import dataclass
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
from ingot.collateral import (
    CloseoutSchedule, GapCashflowPaths, MarginEventSchedule,
    collateralized_closeout_from_raw_marks,
)
from ingot.errors import UnsupportedInputError
from ingot.exposure import CreditInputs, NettingAssignments
from ingot.exposure.lifecycle_credit import BoundNettingCredit, integrate_bound_closeout_credit
from ingot.scenario_identity import canonical_day_counter
from ingot.adapters.scenario_inputs.ore_mpor_credit import (
    OreSourceHazardCurve, build_ore_mpor_source_hazard_curve,
)
from ingot.adapters.scenario_inputs.ore_mpor_artifact import (
    OreMporArtifactLineage, OreMporPredecessorCubes,
)
from ingot.collateral.closeout_types import CollateralizedCloseoutPaths
from ingot.exposure.closeout import CloseoutCreditAdjustment


_UNSUPPORTED_ANALYTICS = (
    "DVA", "FVA", "COLVA", "trade marginal allocation",
    "full Basel exposure report",
)


@dataclass(frozen=True, slots=True)
class OreMporPredecessorXva:
    """Netting-set CVA diagnostic with model, event and raw-source identity."""

    netting_set_id: str
    currency: str
    adjustment: CloseoutCreditAdjustment
    closeout: CollateralizedCloseoutPaths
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
    last_supported_closeout_date: date
    omitted_terminal_events: tuple[tuple[date, date], ...]
    unsupported_analytics: tuple[str, ...]
    terminal_default_intervals_omitted: int
    scope: str = "source-bound IR/FX predecessor swap portfolio; netting-set CVA diagnostic"
    native_comparison: str = "no exact saved native run; historical outputs are non-matching diagnostics"

    def __post_init__(self) -> None:
        omitted = tuple((default, closeout) for default, closeout in self.omitted_terminal_events)
        analytics = tuple(self.unsupported_analytics)
        if (not isinstance(self.adjustment, CloseoutCreditAdjustment)
                or not isinstance(self.closeout, CollateralizedCloseoutPaths)
                or self.closeout.identity.path_ids != self.adjustment.identity.path_ids
                or self.closeout.netting_set != self.netting_set_id
                or self.adjustment.netting_set != self.netting_set_id
                or self.path_count != len(self.closeout.identity.path_ids)
                or not self.stream_algorithm
                or type(self.stream_seed) is not int or self.stream_seed < 0
                or not self.factor_order or self.unsupported_factor_families
                or type(self.terminal_default_intervals_omitted) is not int
                or self.terminal_default_intervals_omitted != len(omitted)
                or any(not isinstance(default, date) or not isinstance(closeout, date)
                       or default >= closeout or closeout <= self.generated_horizon_end
                       for default, closeout in omitted)
                or type(self.generated_horizon_end) is not date
                or type(self.last_supported_closeout_date) is not date
                or self.last_supported_closeout_date > self.generated_horizon_end
                or len(set(analytics)) != len(analytics)
                or analytics != _UNSUPPORTED_ANALYTICS):
            raise ValueError("MPOR XVA result does not carry a complete supported scenario identity")
        hashes = tuple(self.source_sha256)
        if (len({key for key, _ in hashes}) != len(hashes)
                or not hashes or any(len(value) != 64 for _, value in hashes)):
            raise ValueError("MPOR XVA result requires unique source SHA-256 identities")
        if (len(self.source_provenance_sha256) != 64
                or len(self.artifact_sha256) != 64
                or len(self.configuration_sha256) != 64
                or self.adjustment.currency != self.currency.upper()
                or canonical_day_counter(self.closeout.identity.day_counter)
                != self.closeout.identity.day_counter):
            raise ValueError("MPOR XVA result source digest or scenario clock is invalid")
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "factor_order", tuple(self.factor_order))
        object.__setattr__(self, "unsupported_factor_families",
                           tuple(self.unsupported_factor_families))
        object.__setattr__(self, "source_sha256", hashes)
        object.__setattr__(self, "omitted_terminal_events", omitted)
        object.__setattr__(self, "unsupported_analytics", analytics)


def build_ore_mpor_predecessor_xva(
    run: OreMporPredecessorRun, *, netting_set_id: str,
    cubes: OreMporPredecessorCubes | None = None,
) -> OreMporPredecessorXva:
    """Apply the source CSA remuneration, actual-date MPOR and shared CVA kernel.

    Source cashflows use BothPay, so ORE excludes payments in ``(t,t+MPOR]``
    from closeout exposure. The source quote basket is direct HazardRate and is
    built by QuantLib's BackwardFlat hazard curve. DVA/FVA and trade allocation
    remain outside this scoped netting-set CVA diagnostic.
    """
    if not isinstance(run, OreMporPredecessorRun):
        raise TypeError("source-calibrated ORE MPOR predecessor run is required")
    run.assert_sources_unchanged()
    request = run.request
    if not request.cva_requested:
        raise UnsupportedInputError("selected source XVA configuration does not request CVA")
    if request.dva_requested or request.fva_requested:
        raise UnsupportedInputError("this MPOR diagnostic supports source CVA only; DVA/FVA must be disabled")
    if request.resolved_mpor_mode != "ActualDate" or request.resolved_cashflow_mode != "BothPay":
        raise UnsupportedInputError("MPOR CVA diagnostic requires source ActualDate and BothPay semantics")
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
    if (curves.daily_raw.identity != identity
            or curves.daily_numeraires.identity != identity
            or curves.daily_raw.dates != curves.daily_numeraires.dates
            or curves.grid_raw.identity != identity):
        raise UnsupportedInputError("source mark cubes differ from calibrated predecessor identity")
    assignments = NettingAssignments(
        tuple(trade for trade, _ in curves.assignments),
        tuple(net for _, net in curves.assignments),
    )
    if netting_set_id not in assignments.netting_sets:
        raise UnsupportedInputError(f"source portfolio has no trades assigned to {netting_set_id!r}")

    model_dates = run.generated.scenarios.grid.calendar_dates
    horizon_end = curves.daily_raw.dates[-1]
    candidate_default_dates = tuple(model_dates[1:])
    candidate_closeout_dates = tuple(terms.closeout_date(day) for day in candidate_default_dates)
    supported = tuple((default, closeout) for default, closeout in
                      zip(candidate_default_dates, candidate_closeout_dates)
                      if closeout <= horizon_end)
    omitted = tuple((default, closeout) for default, closeout in
                    zip(candidate_default_dates, candidate_closeout_dates)
                    if closeout > horizon_end)
    default_dates = tuple(default for default, _ in supported)
    if not default_dates:
        raise UnsupportedInputError("source simulation grid has no in-horizon MPOR default events")
    closeout_dates = tuple(closeout for _, closeout in supported)
    if omitted and any(default <= supported[-1][0] for default, _ in omitted):
        raise UnsupportedInputError("source MPOR horizon omission is not a terminal event suffix")
    daily_dates = set(curves.daily_raw.dates)
    if any(closeout not in daily_dates for closeout in closeout_dates):
        raise UnsupportedInputError("source closeout dates exceed the available scenario mark horizon")
    closeout_schedule = CloseoutSchedule(default_dates, closeout_dates)
    terms_for_kernel = terms.to_kernel_terms(
        flat_remuneration_rate=0.0,
        transfer_settlement_lag_days=terms.margin_period_days,
    )
    margin_schedule = MarginEventSchedule(
        curves.daily_raw.dates,
        terms.call_dates(run.source.asof, default_dates[-1]),
    )
    selected_trade_indices = tuple(
        index for index, assigned in enumerate(assignments.netting_sets)
        if assigned == netting_set_id
    )
    t0_by_path = tuple(
        sum(curves.daily_raw.marks[i][path][0] for i in selected_trade_indices)
        for path in range(len(identity.path_ids))
    )
    if max(t0_by_path) - min(t0_by_path) > 1e-8:
        raise UnsupportedInputError("predecessor opening netting mark is path-dependent")
    opening = terms.initial_collateral_from_t0_mark(
        t0_by_path[0], value_date=run.source.asof,
    )
    remuneration = build_ore_mpor_remuneration_fixing_ledger(
        run, netting_set_id=netting_set_id,
    )
    gap = GapCashflowPaths(
        closeout_schedule.default_dates, closeout_schedule.closeout_dates,
        tuple(tuple(0.0 for _ in identity.path_ids) for _ in default_dates),
        terms.currency, identity.path_ids, identity,
        "accumulated_to_closeout", "raw", netting_set_id,
        f"{request.resolved_cashflow_mode}:source_paid_flows_excluded_from_gap",
        (), "ore-actual-date-both-pay-zero-gap-v1",
        tuple(() for _ in default_dates),
    )
    raw = collateralized_closeout_from_raw_marks(
        curves.daily_raw, assignments, netting_set_id, margin_schedule,
        closeout_schedule, gap, terms_for_kernel,
        expected_identity=identity, initial_vm=opening.initial_vm,
        remuneration_fixings=remuneration,
    )
    source_curve = build_ore_mpor_source_hazard_curve(run, netting_set_id)
    cp_survival = tuple(
        source_curve.survival(day) for day in (run.source.asof, *default_dates)
    )
    own_name = "DVA_DISABLED_NO_OWN_CURVE"
    credit = CreditInputs(
        (run.source.asof, *default_dates), cp_survival,
        tuple(1.0 for _ in cp_survival), source_curve.recovery, 0.0,
        source_curve.clock_id,
        f"source-hazard:{source_curve.curve_reference}:{source_curve.source_digest};DVA=disabled",
    )
    bound = BoundNettingCredit(
        netting_set_id, terms.currency, identity, netting_set_id, own_name, credit,
    )
    adjustment = integrate_bound_closeout_credit(raw, curves.daily_numeraires, bound)
    source_hashes = tuple(sorted(run.source_sha256))
    source_digest = sha256(json.dumps(source_hashes).encode()).hexdigest()
    run.assert_sources_unchanged()
    return OreMporPredecessorXva(
        netting_set_id, terms.currency, adjustment, raw, source_curve,
        len(identity.path_ids), run.generated.stream_algorithm,
        run.generated.stream_seed, run.source_factor_order,
        run.unsupported_factor_families, source_hashes, source_digest,
        curves.lineage.artifact_sha256, curves.lineage.configuration_sha256,
        horizon_end, closeout_dates[-1], omitted, _UNSUPPORTED_ANALYTICS,
        len(omitted),
    )


__all__ = [
    "OreMporPredecessorXva", "build_ore_mpor_predecessor_xva",
]
