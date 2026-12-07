"""Symmetric-MPOR default-date collateral exposure and one-time deflation."""
from __future__ import annotations

from datetime import timedelta

from ingot.exposure.kernels import (
    NettingAssignments,
    NumerairePaths,
    TradeMarkCube,
)
from ingot.scenario_identity import ScenarioIdentity

from .adapter import _raw_netting_values
from .closeout_types import CloseoutSchedule
from .gap_types import GapCashflowPaths
from .margin import collateral_paths
from .margin_types import CsaTerms, MarginEventSchedule
from .remuneration import PathwiseFixingLedger
from .symmetric_types import (DeflatedSymmetricMporPaths, MporCloseoutHorizon,
                              RawSymmetricMporPaths)


def symmetric_mpor_from_raw_marks(
    marks: TradeMarkCube,
    assignments: NettingAssignments,
    netting_set: str,
    margin_schedule: MarginEventSchedule,
    closeout_schedule: CloseoutSchedule,
    closeout_horizon: MporCloseoutHorizon,
    terms: CsaTerms,
    *,
    expected_identity: ScenarioIdentity,
    initial_vm: float,
    cashflow_mode: str,
    gap_cashflows: GapCashflowPaths | None = None,
    remuneration_fixings: PathwiseFixingLedger | None = None,
) -> RawSymmetricMporPaths:
    """Build raw exposure at each default date using ORE's symmetric convention.

    The default-date mark is netted by set before collateral is subtracted.
    Only settled collateral is in the exposure; pending VM remains visible in
    the result but is not treated as received by default. Closeout dates provide
    the exact MPR horizon and are not used to substitute a future mark. Under
    the required ``BothPay`` mode, supplied gap cashflows are recorded as
    excluded and do not alter exposure.

    ``initial_vm`` must be explicit, including zero. The caller supplies the
    source-built opening balance and exact observation/call grids; this kernel
    does not construct daily calls or interpolate between simulation dates.
    """
    if cashflow_mode != "BothPay":
        raise ValueError("symmetric-MPOR collateral bridge supports only explicit BothPay cashflow mode")
    values = _raw_netting_values(marks, assignments, netting_set, margin_schedule,
                                 terms, expected_identity)
    if not isinstance(closeout_schedule, CloseoutSchedule):
        raise TypeError("typed CloseoutSchedule is required")
    if not isinstance(closeout_horizon, MporCloseoutHorizon):
        raise TypeError("typed MporCloseoutHorizon is required separately from transfer settlement")
    if not isinstance(initial_vm, (int, float)):
        raise TypeError("initial_vm must be an explicit finite currency amount")
    if marks.identity != expected_identity:
        raise ValueError("raw marks must match the expected scenario identity")
    if remuneration_fixings is not None and (
            not isinstance(remuneration_fixings, PathwiseFixingLedger)
            or remuneration_fixings.identity != expected_identity
            or remuneration_fixings.path_ids != marks.path_ids
            or remuneration_fixings.currency != terms.currency):
        raise ValueError("pathwise fixing ledger must match the collateral scenario, paths and currency")
    if (closeout_schedule.default_dates[0] < expected_identity.clock_reference_date
            or margin_schedule.dates[0] != expected_identity.clock_reference_date):
        raise ValueError("symmetric-MPOR schedules must start from the scenario reference date")
    dates = marks.dates
    index = {day: i for i, day in enumerate(dates)}
    if any(day not in index for day in (*closeout_schedule.default_dates,
                                        *closeout_schedule.closeout_dates)):
        raise ValueError("default and closeout dates must exist on the exact raw mark grid")
    for default, closeout in zip(closeout_schedule.default_dates, closeout_schedule.closeout_dates):
        if closeout - default != timedelta(days=closeout_horizon.calendar_days):
            raise ValueError("symmetric-MPOR closeout date must match the typed default-to-closeout horizon")

    if gap_cashflows is not None:
        if not isinstance(gap_cashflows, GapCashflowPaths):
            raise TypeError("gap cashflows must be typed raw GapCashflowPaths")
        if (gap_cashflows.identity != expected_identity
                or gap_cashflows.path_ids != expected_identity.path_ids):
            raise ValueError("gap cashflows must match the symmetric-MPOR scenario identity and path order")
        if (gap_cashflows.default_dates != closeout_schedule.default_dates
                or gap_cashflows.closeout_dates != closeout_schedule.closeout_dates):
            raise ValueError("gap cashflow dates must match the exact symmetric-MPOR event axes")
        if (gap_cashflows.currency != terms.currency
                or gap_cashflows.netting_set != netting_set):
            raise ValueError("gap cashflow currency and netting set must match the CSA")
        gap_source_ledger_id = gap_cashflows.source_ledger_id
        gap_source_payment_ids = gap_cashflows.source_payment_ids
        excluded_gap_amounts = gap_cashflows.amounts
        excluded_gap_payment_ids = gap_cashflows.included_payment_ids
    else:
        gap_source_ledger_id = None
        gap_source_payment_ids = ()
        excluded_gap_amounts = tuple(tuple(0.0 for _ in marks.path_ids)
                                     for _ in closeout_schedule.default_dates)
        excluded_gap_payment_ids = tuple(() for _ in closeout_schedule.default_dates)

    # Calls continue through the default date. Their newly scheduled transfer
    # is still pending there and is retained separately from settled balance.
    states = collateral_paths(dates, values, margin_schedule, terms,
                              initial_vm=float(initial_vm),
                              remuneration_fixings=remuneration_fixings)
    default_indices = tuple(index[day] for day in closeout_schedule.default_dates)
    raw_exposure = tuple(
        tuple(values[di][path] - states.settled[di][path]
              for path in range(len(marks.path_ids)))
        for di in default_indices
    )
    settled = tuple(states.settled[di] for di in default_indices)
    pending = tuple(states.pending[di] for di in default_indices)
    return RawSymmetricMporPaths(
        default_dates=closeout_schedule.default_dates,
        closeout_dates=closeout_schedule.closeout_dates,
        closeout_horizon=closeout_horizon,
        raw_exposure=raw_exposure,
        frozen_settled_collateral=settled,
        pending_vm=pending,
        excluded_gap_amounts=excluded_gap_amounts,
        currency=terms.currency,
        clock_id=marks.clock_id,
        path_ids=marks.path_ids,
        identity=expected_identity,
        netting_set=netting_set,
        cashflow_mode="BothPay",
        gap_source_ledger_id=gap_source_ledger_id,
        gap_source_payment_ids=gap_source_payment_ids,
        gap_excluded_payment_ids=excluded_gap_payment_ids,
    )


def deflate_symmetric_mpor_paths(
    raw: RawSymmetricMporPaths,
    numeraires: NumerairePaths,
) -> DeflatedSymmetricMporPaths:
    """Divide raw symmetric-MPOR exposure and balances by ``N(default)`` once.

    ``NumerairePaths`` enforces positive path values and ``N(0)=1``. This
    bridge requires the exact default dates on the supplied numeraire grid and
    does not accept an already deflated path type, a discount curve, or an
    interpolation rule.
    """
    if isinstance(raw, DeflatedSymmetricMporPaths):
        raise TypeError("symmetric-MPOR paths are already deflated; a second deflation is forbidden")
    if not isinstance(raw, RawSymmetricMporPaths):
        raise TypeError("typed RawSymmetricMporPaths are required")
    if not isinstance(numeraires, NumerairePaths):
        raise TypeError("typed NumerairePaths are required")
    if raw.identity != numeraires.identity or raw.path_ids != numeraires.path_ids:
        raise ValueError("raw collateral and numeraire path identities and ordering must match")
    if raw.clock_id != numeraires.clock_id:
        raise ValueError("raw collateral and numeraire clocks must match")
    index = {day: i for i, day in enumerate(numeraires.dates)}
    if any(day not in index for day in raw.default_dates):
        raise ValueError("each default date must exist on the exact numeraire grid")
    factors = tuple(tuple(numeraires.values[path][index[day]]
                          for path in range(len(raw.path_ids)))
                    for day in raw.default_dates)

    def divide(matrix):
        return tuple(tuple(matrix[event][path] / factors[event][path]
                           for path in range(len(raw.path_ids)))
                     for event in range(len(raw.default_dates)))

    return DeflatedSymmetricMporPaths(
        raw_paths=raw,
        reference_numeraires=tuple(row[0] for row in numeraires.values),
        default_numeraires=factors,
        deflated_exposure=divide(raw.raw_exposure),
        deflated_frozen_settled_collateral=divide(raw.frozen_settled_collateral),
        deflated_pending_vm=divide(raw.pending_vm),
    )


def deflated_symmetric_mpor_from_raw_marks(
    marks: TradeMarkCube,
    assignments: NettingAssignments,
    netting_set: str,
    margin_schedule: MarginEventSchedule,
    closeout_schedule: CloseoutSchedule,
    closeout_horizon: MporCloseoutHorizon,
    terms: CsaTerms,
    numeraires: NumerairePaths,
    *,
    expected_identity: ScenarioIdentity,
    initial_vm: float,
    cashflow_mode: str,
    gap_cashflows: GapCashflowPaths | None = None,
    remuneration_fixings: PathwiseFixingLedger | None = None,
) -> DeflatedSymmetricMporPaths:
    """Compose raw symmetric-MPOR collateralization with one default-date deflation."""
    raw = symmetric_mpor_from_raw_marks(
        marks, assignments, netting_set, margin_schedule, closeout_schedule,
        closeout_horizon, terms, expected_identity=expected_identity, initial_vm=initial_vm,
        cashflow_mode=cashflow_mode, gap_cashflows=gap_cashflows,
        remuneration_fixings=remuneration_fixings,
    )
    return deflate_symmetric_mpor_paths(raw, numeraires)
