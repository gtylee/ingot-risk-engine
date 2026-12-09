"""Exact same-path legal netting and static CVA/DVA reaggregation.

A changed legal net is rebuilt from all of its current trade rows in
portfolio order. Neither old net marks nor PFE are added/subtracted.
Unchanged nets retain their immutable profiles and credit result rows.
Public cubes retain canonical [trade,path,date] values through immutable
row owners; unchanged raw and deflated rows are shared by identity. Only
newly priced rows are deflated and dense materialization is caller-explicit.
No CSA/MPOR, funding or model changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field


from ingot.conventions.runtime import quantlib_runtime_identity
from ingot.domain.native_analytics import (
    NativeCreditConfiguration, NativeExposureResult, NativeXvaResult,
)
from ingot.errors import UnsupportedAnalyticsError
from ingot.exposure.array_storage import BlockFloat64Array, Float64Array
from ingot.exposure.kernels import (
    TradeMarkCube, DiscountedMarkCube, aggregate_raw_exposures,
    aggregate_exposures, compute_cva_dva,
)
from ingot.exposure.native import (
    CounterpartyMarkAssignment, credit_inputs_for_assignments,
    netting_assignments,
)
from ingot.native_cross_currency import CrossCurrencyLgmRequest
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.paths import ScenarioPaths

from .audit import source_identity
from .credit import _validate_static_credit
from .native_lgm_book import SameGridMarkGeneration
from .net_storage import assemble_block_cubes, estimate_cube_workspace, retained_cube_payload


_DEFAULT_CUBE_BUDGET = 128 * 1024**2
_BASIS = "native_static_uncollateralized_bilateral"
_INTEGRATION = "deflated_right_endpoint_survival_decrements"


class NettingReaggregationIncompatible(UnsupportedAnalyticsError):
    """Exact same-path reaggregation cannot be reused; caller may run cold."""


@dataclass(frozen=True, slots=True, kw_only=True)
class NettingXvaReceipt:
    """Actual value-generation work; only current objects are retained."""

    source_digest: str
    path_source_digest: str
    runtime_identity: str
    scenario_identity: ScenarioIdentity
    grid_fingerprint: str
    model_spec_fingerprint: str
    assignments: tuple[CounterpartyMarkAssignment, ...]
    reaggregated_netting_sets: tuple[str, ...]
    reused_netting_sets: tuple[str, ...]
    removed_netting_sets: tuple[str, ...]
    reintegrated_netting_sets: tuple[str, ...]
    reused_credit_netting_sets: tuple[str, ...]
    deflated_trade_ids: tuple[str, ...]
    reused_deflated_trade_ids: tuple[str, ...]
    cube_rebuilt: bool  # metadata pair, not a dense buffer
    cube_payload_bytes: int  # new immutable deflated row bytes only
    cube_retained_bytes: int  # unique raw/deflated owner payloads in this generation
    cube_workspace_bytes: int  # conservative extra array/aggregation workspace
    dense_materialized: bool = False
    basis: str = _BASIS
    integration: str = _INTEGRATION


@dataclass(frozen=True, slots=True, init=False, eq=False)
class NettingXvaGeneration:
    """Immutable result of the typed same-grid path mark book.

    The generation owns no parent generation and no alternate net cube.
    Raw public cube owners are the mark book's immutable rows; deflated
    owners remain once-deflated and are reused across generations.
    """

    book: SameGridMarkGeneration = field(repr=False)
    exposure: NativeExposureResult = field(repr=False)
    xva: NativeXvaResult
    receipt: NettingXvaReceipt

    def __init__(self, *args, **kwargs):
        raise TypeError("netting generations must be prepared or updated by native netting XVA")

    @property
    def request(self) -> CrossCurrencyLgmRequest:
        return self.book.request

    @property
    def paths(self) -> ScenarioPaths:
        return self.book.paths


def _assignments(request: CrossCurrencyLgmRequest) -> tuple[CounterpartyMarkAssignment, ...]:
    return tuple(CounterpartyMarkAssignment(
        trade_id=trade.trade_id, counterparty=trade.counterparty,
        netting_set=trade.netting_set,
    ) for trade in request.portfolio.trades)


def _require_runtime(expected: str) -> None:
    if quantlib_runtime_identity() != expected:
        raise ValueError("QuantLib runtime changed since same-grid mark valuation")


def _validate_book(book: SameGridMarkGeneration) -> tuple[CounterpartyMarkAssignment, ...]:
    if type(book) is not SameGridMarkGeneration or type(book.request) is not CrossCurrencyLgmRequest:
        raise TypeError("netting XVA requires a trusted native same-grid mark generation")
    request, paths = book.request, book.paths
    if type(paths) is not ScenarioPaths or book.source_digest != source_identity(request):
        raise ValueError("mark book source or scenario receipt differs")
    _require_runtime(book.runtime_identity)
    assignments = _assignments(request)
    dates = paths.grid.calendar_dates
    expected_ids = tuple(row.trade_id for row in assignments)
    if (tuple(book.marks) != expected_ids or not set(request.scenario.observation_dates) <= set(dates)
            or dates[0] != request.context.asof
            or paths.base_currency != request.context.base_currency
            or paths.measure_currency != request.context.base_currency
            or paths.measure != "LGM"
            or paths.index_convention_identity != request.market.index_conventions.identity
            or len(paths.path_ids) != request.scenario.path_count):
        raise ValueError("mark book trade, scenario, reporting or clock basis differs")
    shape = (len(dates), len(paths.path_ids))
    if any(type(owner) is not Float64Array or owner.shape != shape
           for owner in book.marks.values()):
        raise ValueError("each mark must be immutable native float64 on the exact date/path axes")
    _validate_static_credit(credit=request.credit, assignments=assignments, request=request)
    return assignments


def _validate_generation(generation: NettingXvaGeneration) -> tuple[CounterpartyMarkAssignment, ...]:
    if type(generation) is not NettingXvaGeneration:
        raise TypeError("previous netting state must be a trusted native netting generation")
    book, exposure, xva, receipt = (
        generation.book, generation.exposure, generation.xva, generation.receipt)
    assignments = _validate_book(book)
    paths = book.paths
    raw, deflated = exposure.raw_cube, exposure.deflated_cube
    if (type(exposure) is not NativeExposureResult or type(xva) is not NativeXvaResult
            or type(receipt) is not NettingXvaReceipt
            or receipt.source_digest != book.source_digest
            or receipt.path_source_digest != book.path_source_digest
            or receipt.runtime_identity != book.runtime_identity
            or receipt.scenario_identity != paths.identity
            or receipt.grid_fingerprint != paths.grid_fingerprint
            or receipt.model_spec_fingerprint != paths.model_spec_fingerprint
            or receipt.assignments != assignments
            or receipt.basis != _BASIS or receipt.integration != _INTEGRATION
            or xva.integration != _INTEGRATION
            or raw.identity != paths.identity or deflated.identity != paths.identity
            or raw.dates != paths.grid.calendar_dates or deflated.dates != raw.dates
            or exposure.assignments != netting_assignments(assignments)
            or exposure.observations != book.request.scenario.observation_dates
            or type(raw.marks) is not BlockFloat64Array or type(deflated.values) is not BlockFloat64Array
            or not raw.marks.transpose_rows or not deflated.values.transpose_rows
            or raw.trade_ids != tuple(book.marks)
            or any(raw.marks.row_owner(i) is not owner for i, owner in enumerate(book.marks.values()))
            or receipt.dense_materialized
            or receipt.cube_retained_bytes != retained_cube_payload(raw, deflated)
            or tuple(xva.by_netting_set) != tuple(row.netting_set for row in book.request.credit.netting_sets)):
        raise ValueError("previous netting generation valuation/credit basis differs")
    return assignments


def _membership(assignments):
    groups = {}
    for row in assignments:
        groups.setdefault(row.netting_set, []).append((row.trade_id, row.counterparty))
    return {key: tuple(rows) for key, rows in groups.items()}


def _reused_marks(previous: NettingXvaGeneration | None, book: SameGridMarkGeneration) -> tuple[str, ...]:
    if previous is None:
        return ()
    old_marks = previous.book.marks
    # The trusted book reuses a value owner only when all of its actual
    # pricing dependencies match. Reordering, net membership or legal owner
    # changes alone must not manufacture a new valuation dependency.
    return tuple(key for key, owner in book.marks.items() if old_marks.get(key) is owner)


def _profile_changes(book, previous, assignments, changed):
    old_groups = {} if previous is None else _membership(previous.receipt.assignments)
    new_groups = _membership(assignments)
    quantile_changed = (previous is not None and
        previous.request.scenario.pfe_quantile != book.request.scenario.pfe_quantile)
    changed = set(changed)
    affected = tuple(key for key, rows in new_groups.items()
                     if quantile_changed or rows != old_groups.get(key)
                     or any(trade_id in changed for trade_id, _ in rows))
    affected_set = set(affected)
    reused = tuple(key for key in new_groups if key not in affected_set)
    removed = tuple(key for key in old_groups if key not in new_groups)
    return new_groups, affected, reused, removed


def _profiles(
    book: SameGridMarkGeneration,
    previous: NettingXvaGeneration | None,
    assignments: tuple[CounterpartyMarkAssignment, ...],
    raw: TradeMarkCube,
    deflated: DiscountedMarkCube,
    new_groups: dict,
    affected: tuple[str, ...], reused: tuple[str, ...], removed: tuple[str, ...],
) -> NativeExposureResult:
    quantile = book.request.scenario.pfe_quantile
    netting = netting_assignments(assignments)

    if affected:
        selected = None if len(affected) == len(new_groups) else affected
        # Native reduction order, exact full distribution and positive/negative
        # parts for each affected legal net. Never sum PFE or old net marks.
        raw_profiles = aggregate_raw_exposures(raw, netting, quantile=quantile,
                                               netting_sets=selected)
        deflated_profiles = aggregate_exposures(deflated, netting, quantile=quantile,
                                                netting_sets=selected)
    else:
        raw_profiles, deflated_profiles = {}, {}
    if previous is not None:
        raw_profiles.update({key: previous.exposure.profiles[key] for key in reused})
        deflated_profiles.update({key: previous.exposure.deflated_profiles[key] for key in reused})
        if (not affected and not removed and raw is previous.exposure.raw_cube
                and deflated is previous.exposure.deflated_cube and netting == previous.exposure.assignments):
            return previous.exposure
    exposure = NativeExposureResult(
        raw, deflated, netting,
        {key: raw_profiles[key] for key in new_groups},
        {key: deflated_profiles[key] for key in new_groups},
        book.request.scenario.observation_dates,
    )
    return exposure


def _credit(
    book: SameGridMarkGeneration,
    previous: NettingXvaGeneration | None,
    exposure: NativeExposureResult,
    assignments: tuple[CounterpartyMarkAssignment, ...],
    affected: tuple[str, ...],
) -> tuple[NativeXvaResult, tuple[str, ...], tuple[str, ...]]:
    new = {row.netting_set: row for row in book.request.credit.netting_sets}
    old = {} if previous is None else {row.netting_set: row for row in previous.request.credit.netting_sets}
    affected = set(affected)
    def changed_credit_profile(key):
        if key not in affected:
            return False
        if previous is None or key not in previous.exposure.deflated_profiles:
            return True
        before, after = previous.exposure.deflated_profiles[key], exposure.deflated_profiles[key]
        return before.epe != after.epe or before.ene != after.ene
    # Quantile-only changes and exact offsetting mark changes need not
    # reintegrate unchanged EPE/ENE against unchanged credit curves.
    computed = tuple(key for key, row in new.items()
                     if row != old.get(key) or changed_credit_profile(key))
    computed_set = set(computed)
    reused = tuple(key for key in new if key not in computed_set)
    updated = {}
    if computed:
        # Exact changed-net static credit sampling and native once-deflated
        # endpoint integration. Validation of the complete book occurred
        # before allocating cubes.
        credits = credit_inputs_for_assignments(
            credit=NativeCreditConfiguration(netting_sets=tuple(new[key] for key in computed)),
            assignments=tuple(row for row in assignments if row.netting_set in computed_set),
            dates=exposure.raw_cube.dates, clock_id=exposure.raw_cube.clock_id,
        )
        for key, value in credits.items():
            updated[key] = compute_cva_dva(exposure.deflated_profiles[key], value)
    if previous is not None:
        if not computed and tuple(new) == tuple(previous.xva.by_netting_set):
            return previous.xva, computed, reused
        updated.update({key: previous.xva.by_netting_set[key] for key in reused})
    return NativeXvaResult({key: updated[key] for key in new}), computed, reused


def _run(
    book: SameGridMarkGeneration,
    previous: NettingXvaGeneration | None,
    *,
    max_cube_bytes: int,
) -> NettingXvaGeneration:
    if type(max_cube_bytes) is not int or max_cube_bytes < 0:
        raise ValueError("cube workspace budget must be a nonnegative integer")
    assignments = _validate_book(book)
    if previous is not None:
        _validate_generation(previous)
        if (book.paths is not previous.paths
                or book.runtime_identity != previous.book.runtime_identity
                or book.path_source_digest != previous.book.path_source_digest):
            raise NettingReaggregationIncompatible("same-grid update must retain the exact original path owner")
        if book is previous.book:
            return previous
        old_own = {row.netting_set: row.own_curve.obligor for row in previous.request.credit.netting_sets}
        if any(row.netting_set in old_own and row.own_curve.obligor != old_own[row.netting_set]
               for row in book.request.credit.netting_sets):
            raise NettingReaggregationIncompatible("own obligor identity changed; full valuation source required")
    reused_rows = _reused_marks(previous, book)
    reused_set = set(reused_rows)
    changed = tuple(key for key in book.marks if key not in reused_set)
    groups, affected, reused_nets, removed = _profile_changes(book, previous, assignments, changed)
    new_payload, workspace = estimate_cube_workspace(book, previous, changed, groups, affected)
    if workspace > max_cube_bytes:
        raise NettingReaggregationIncompatible(
            "immutable row deflation and affected-net reaggregation exceeds its workspace budget "
            f"({workspace} > {max_cube_bytes} bytes)")
    raw, deflated, rebuilt = assemble_block_cubes(book, previous, reused_rows)
    exposure = _profiles(book, previous, assignments, raw, deflated,
                         groups, affected, reused_nets, removed)
    xva, integrated, reused_credit = _credit(book, previous, exposure, assignments, affected)
    paths = book.paths
    receipt = NettingXvaReceipt(
        source_digest=book.source_digest, path_source_digest=book.path_source_digest,
        runtime_identity=book.runtime_identity,
        scenario_identity=paths.identity, grid_fingerprint=paths.grid_fingerprint,
        model_spec_fingerprint=paths.model_spec_fingerprint, assignments=assignments,
        reaggregated_netting_sets=affected, reused_netting_sets=reused_nets,
        removed_netting_sets=removed, reintegrated_netting_sets=integrated,
        reused_credit_netting_sets=reused_credit,
        deflated_trade_ids=changed, reused_deflated_trade_ids=reused_rows,
        cube_rebuilt=rebuilt,
        cube_payload_bytes=new_payload, cube_retained_bytes=retained_cube_payload(raw, deflated),
        cube_workspace_bytes=workspace,
    )
    _require_runtime(book.runtime_identity)
    generation = object.__new__(NettingXvaGeneration)
    for name, value in (("book", book), ("exposure", exposure), ("xva", xva), ("receipt", receipt)):
        object.__setattr__(generation, name, value)
    return generation


def prepare_netting_xva(
    book: SameGridMarkGeneration, *, max_cube_bytes: int = _DEFAULT_CUBE_BUDGET,
) -> NettingXvaGeneration:
    """Aggregate a complete trusted mark generation using native kernels."""
    return _run(book, None, max_cube_bytes=max_cube_bytes)


def update_netting_xva(
    previous: NettingXvaGeneration, book: SameGridMarkGeneration,
    *, max_cube_bytes: int = _DEFAULT_CUBE_BUDGET,
) -> NettingXvaGeneration:
    """Rebuild only affected legal-net profiles and static credit rows."""
    return _run(book, previous, max_cube_bytes=max_cube_bytes)


__all__ = [
    "NettingXvaReceipt", "NettingXvaGeneration", "NettingReaggregationIncompatible",
    "prepare_netting_xva", "update_netting_xva",
]
