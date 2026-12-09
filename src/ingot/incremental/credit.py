"""Exact credit-only reruns of the native uncollateralized multicurrency XVA lane.

A generation owns one immutable valuation source, scenario and exposure
result. Credit updates do not change the scenario, marks, netting or exposure
profiles. Only changed static credit rows are integrated on the original
once-deflated profiles; the native endpoint kernel is the sole XVA arithmetic.

This is an in-memory generation, not a portable cache format, CSA/MPOR or
funding engine. Failed updates never publish a partial generation. Runtime
calendar and valuation-setting drift is rejected before cache reuse and
before generation publication; there must be no concurrent, out-of-band
QuantLib state mutation during a calculation.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Literal

from ingot.credit.curves import HazardRateNodes, SurvivalProbabilityNodes
from ingot.domain.native_analytics import (
    NativeCreditConfiguration, NativeExposureResult, NativeNettingCredit,
    NativeXvaResult,
)
from ingot.exposure.array_storage import BlockFloat64Array, Float64Array
from ingot.exposure.kernels import (
    DeflatedExposureProfiles, ExposureProfiles, compute_cva_dva,
)
from ingot.exposure.native import (
    CounterpartyMarkAssignment, credit_inputs_for_assignments, netting_assignments,
    validate_credit_coverage,
)
from ingot.native_cross_currency import CrossCurrencyLgmRequest, run_cross_currency_lgm
from ingot.conventions.runtime import quantlib_runtime_identity
from ingot.provenance.canonical import canonical_digest
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.paths import ScenarioPaths


_CREDIT_BASIS = "native_static_uncollateralized_bilateral"
_INTEGRATION = "deflated_right_endpoint_survival_decrements"
_GRID_POLICY = "observation_dates_plus_contractual_fixings_and_payments"
_SOURCE_FIELDS = ("context", "portfolio", "market", "market_configuration",
                  "model", "scenario", "spots", "settings")


def _valuation_source_digest(request: CrossCurrencyLgmRequest) -> str:
    """Canonical noncredit source, explicitly including tuple-keyed fixings.

    Scenario IDs alone do not bind trade terms or netting; the complete
    noncredit source does. Mapping order is not part of valuation source,
    whereas ordered portfolio/curve/model/scenario axes are.
    """
    if {value.name for value in fields(request)} != set(_SOURCE_FIELDS) | {"credit"}:
        raise TypeError("native request schema changed; credit-only source must be reviewed")
    market = request.market
    return canonical_digest((
        "native-credit-only-valuation-source-v1",
        request.context, request.portfolio,
        market.asof, market.curves,
        tuple(sorted((index, day, rate)
                     for (index, day), rate in market.fixings.items())),
        market.provenance, market.index_conventions,
        market.index_convention_identity,
        request.market_configuration, request.model, request.scenario,
        request.spots, request.settings,
    ))


def _assignments(request: CrossCurrencyLgmRequest) -> tuple[CounterpartyMarkAssignment, ...]:
    return tuple(CounterpartyMarkAssignment(
        trade_id=trade.trade_id, counterparty=trade.counterparty,
        netting_set=trade.netting_set,
    ) for trade in request.portfolio.trades)


def _validate_static_credit(
    *, credit: NativeCreditConfiguration,
    assignments: tuple[CounterpartyMarkAssignment, ...],
    request: CrossCurrencyLgmRequest,
) -> dict[str, NativeNettingCredit]:
    # Strict typed inputs: do not accept arbitrary survival callbacks or
    # subclasses with a different credit/funding/collateral implementation.
    if (type(credit) is not NativeCreditConfiguration
            or any(type(row) is not NativeNettingCredit
                   or type(row.counterparty_curve) not in (HazardRateNodes, SurvivalProbabilityNodes)
                   or type(row.own_curve) not in (HazardRateNodes, SurvivalProbabilityNodes)
                   for row in credit.netting_sets)):
        raise TypeError("credit-only XVA requires exact typed native static credit rows")
    return validate_credit_coverage(
        credit=credit, assignments=assignments, asof=request.context.asof,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class CreditOnlyXvaReceipt:
    """Semantic lineage for one published generation, not a cache key by shape."""

    generation: int
    generation_id: str
    parent_generation_id: str | None
    valuation_source_digest: str
    credit_digest: str
    quantlib_runtime_identity: str
    scenario_identity: ScenarioIdentity
    grid_fingerprint: str
    model_spec_fingerprint: str
    assignments: tuple[CounterpartyMarkAssignment, ...]
    changed_netting_sets: tuple[str, ...]
    reused_netting_sets: tuple[str, ...]
    basis: Literal["native_static_uncollateralized_bilateral"] = _CREDIT_BASIS
    integration: Literal["deflated_right_endpoint_survival_decrements"] = _INTEGRATION


@dataclass(frozen=True, slots=True, init=False, eq=False)
class CreditOnlyXvaGeneration:
    """Trusted immutable output of the cold native run or exact credit update.

    Cannot be assembled by a caller from unrelated path/profile arrays.
    The original request and the actual immutable valuation arrays are
    retained. Every successful update shares the same path/exposure
    objects; neither a full cube hash nor any repricing is required.
    """

    request: CrossCurrencyLgmRequest = field(repr=False)
    paths: ScenarioPaths = field(repr=False)
    exposure: NativeExposureResult = field(repr=False)
    xva: NativeXvaResult
    receipt: CreditOnlyXvaReceipt

    def __init__(self, *args, **kwargs):
        raise TypeError("credit generations must be prepared or rerun by the native credit-only API")


def _validate_valuation_basis(
    request: CrossCurrencyLgmRequest, paths: ScenarioPaths,
    exposure: NativeExposureResult, xva: NativeXvaResult,
    assignments: tuple[CounterpartyMarkAssignment, ...],
    *, verify_path_order: bool = False,
) -> None:
    """Check actual typed value, legal-net and scenario axes, without scanning cubes."""
    if (type(paths) is not ScenarioPaths or type(exposure) is not NativeExposureResult
            or type(xva) is not NativeXvaResult):
        raise TypeError("credit-only generation requires native scenario/exposure/XVA")
    raw, deflated = exposure.raw_cube, exposure.deflated_cube
    dates = paths.grid.calendar_dates
    identity = paths.identity
    if (identity.clock_reference_date != request.context.asof
            or identity.base_currency != request.context.base_currency
            or identity.measure_currency != request.context.base_currency
            or identity.measure != "LGM"
            or len(identity.path_ids) != request.scenario.path_count
            or (verify_path_order and identity.path_ids != tuple(range(request.scenario.path_count)))
            or paths.index_convention_identity != request.market.index_conventions.identity
            or raw.identity != identity or deflated.identity != identity
            or raw.dates != dates or deflated.dates != dates
            or exposure.observations != request.scenario.observation_dates
            or not set(exposure.observations) <= set(dates)
            or exposure.grid_policy != _GRID_POLICY
            or exposure.assignments != netting_assignments(assignments)
            or type(raw.marks) not in (Float64Array, BlockFloat64Array)
            or type(deflated.values) not in (Float64Array, BlockFloat64Array)
            or xva.integration != _INTEGRATION):
        raise ValueError("credit-only valuation source, scenario, netting or integration basis differs")
    if (tuple(xva.by_netting_set) != tuple(row.netting_set for row in request.credit.netting_sets)
            or set(exposure.profiles) != set(xva.by_netting_set)
            or set(exposure.deflated_profiles) != set(xva.by_netting_set)
            or any(type(profile) is not ExposureProfiles for profile in exposure.profiles.values())
            or any(type(profile) is not DeflatedExposureProfiles
                   for profile in exposure.deflated_profiles.values())):
        raise ValueError("credit-only XVA requires original raw and once-deflated profiles for each net")


def _publish(
    *, request: CrossCurrencyLgmRequest, paths: ScenarioPaths,
    exposure: NativeExposureResult, xva: NativeXvaResult,
    assignments: tuple[CounterpartyMarkAssignment, ...],
    source_digest: str, runtime_identity: str, parent: CreditOnlyXvaReceipt | None,
    changed: tuple[str, ...], reused: tuple[str, ...],
) -> CreditOnlyXvaGeneration:
    _validate_valuation_basis(request, paths, exposure, xva, assignments,
                              verify_path_order=parent is None)
    credit_digest = canonical_digest(request.credit)
    version = 0 if parent is None else parent.generation + 1
    parent_id = None if parent is None else parent.generation_id
    generation_id = canonical_digest((
        "native-credit-only-generation-v2", version, parent_id, source_digest,
        credit_digest, runtime_identity, paths.identity.run_id, paths.grid_fingerprint,
        paths.model_spec_fingerprint, _CREDIT_BASIS, _INTEGRATION,
    ))
    receipt = CreditOnlyXvaReceipt(
        generation=version, generation_id=generation_id,
        parent_generation_id=parent_id, valuation_source_digest=source_digest,
        credit_digest=credit_digest, quantlib_runtime_identity=runtime_identity,
        scenario_identity=paths.identity,
        grid_fingerprint=paths.grid_fingerprint,
        model_spec_fingerprint=paths.model_spec_fingerprint,
        assignments=assignments, changed_netting_sets=changed, reused_netting_sets=reused,
    )
    _require_runtime(runtime_identity)
    generation = object.__new__(CreditOnlyXvaGeneration)
    for name, value in (("request", request), ("paths", paths),
                        ("exposure", exposure), ("xva", xva), ("receipt", receipt)):
        object.__setattr__(generation, name, value)
    return generation


def _require_runtime(expected: str) -> None:
    # QuantLib calendars/settings have process-global mutable state that
    # is not described by the otherwise immutable typed native request.
    # Check before reusing the old valuation and after doing new work.
    if quantlib_runtime_identity() != expected:
        raise ValueError("QuantLib runtime changed since credit valuation; prepare a fresh generation")


def prepare_credit_only_xva(request: CrossCurrencyLgmRequest) -> CreditOnlyXvaGeneration:
    """Run the ordinary native swap/FX calculation once and bind its generation."""
    if type(request) is not CrossCurrencyLgmRequest:
        raise TypeError("credit-only XVA supports the typed native cross-currency static lane only")
    assignments = _assignments(request)
    _validate_static_credit(credit=request.credit, assignments=assignments, request=request)
    source_digest = _valuation_source_digest(request)
    runtime_identity = quantlib_runtime_identity()
    paths, exposure, xva = run_cross_currency_lgm(request)
    return _publish(
        request=request, paths=paths, exposure=exposure, xva=xva,
        assignments=assignments, source_digest=source_digest,
        runtime_identity=runtime_identity, parent=None,
        changed=tuple(row.netting_set for row in request.credit.netting_sets), reused=(),
    )


def _require_generation(generation: CreditOnlyXvaGeneration) -> CreditOnlyXvaReceipt:
    if type(generation) is not CreditOnlyXvaGeneration:
        raise TypeError("credit-only rerun requires a trusted native credit generation")
    receipt = generation.receipt
    if (type(receipt) is not CreditOnlyXvaReceipt or receipt.basis != _CREDIT_BASIS
            or receipt.integration != _INTEGRATION
            or receipt.scenario_identity != generation.paths.identity
            or receipt.grid_fingerprint != generation.paths.grid_fingerprint
            or receipt.model_spec_fingerprint != generation.paths.model_spec_fingerprint
            or receipt.assignments != _assignments(generation.request)
            or receipt.credit_digest != canonical_digest(generation.request.credit)
            or set(receipt.changed_netting_sets) & set(receipt.reused_netting_sets)
            or set(receipt.changed_netting_sets) | set(receipt.reused_netting_sets)
               != set(generation.xva.by_netting_set)):
        raise ValueError("credit-only generation lineage or valuation basis differs")
    _require_runtime(receipt.quantlib_runtime_identity)
    _validate_valuation_basis(
        generation.request, generation.paths, generation.exposure,
        generation.xva, receipt.assignments,
    )
    return receipt


def assert_credit_only_source(
    generation: CreditOnlyXvaGeneration, request: CrossCurrencyLgmRequest,
) -> None:
    """Reject a full requested source whose noncredit fields changed.

    The standalone rerun accepts only a credit object; callers coordinating
    full-request snapshots can use this additional precondition. The
    scenario seed, model/curves, conventions, fixings, trade terms/order,
    counterparty/netting, observations and settings must be unchanged.
    """
    receipt = _require_generation(generation)
    if type(request) is not CrossCurrencyLgmRequest:
        raise TypeError("credit-only source must be the typed native cross-currency request")
    if (any(getattr(request, name) != getattr(generation.request, name)
            for name in _SOURCE_FIELDS)
            or _valuation_source_digest(request) != receipt.valuation_source_digest):
        raise ValueError("credit-only source changed outside static credit inputs")


def rerun_credit_only_xva(
    generation: CreditOnlyXvaGeneration, *, credit: NativeCreditConfiguration,
) -> CreditOnlyXvaGeneration:
    """Integrate only changed net credit curves/recoveries, atomically.

    Any invalid credit inputs or failure to sample survival leave the old
    generation intact. Same exact credit inputs return the original object.
    The new configured net order is preserved even for ordering-only
    changes, which require no new credit integration.
    """
    receipt = _require_generation(generation)
    previous = generation.request
    new_rows = _validate_static_credit(
        credit=credit, assignments=receipt.assignments, request=previous,
    )
    old_rows = {row.netting_set: row for row in previous.credit.netting_sets}
    if any(row.own_curve.obligor != old_rows[key].own_curve.obligor
           for key, row in new_rows.items()):
        raise ValueError("credit-only rerun cannot change the own obligor identity")
    if credit == previous.credit:
        return generation

    changed = tuple(key for key, row in new_rows.items() if row != old_rows[key])
    reused = tuple(key for key in new_rows if key not in changed)
    updates = {}
    if changed:
        # Use the existing native credit input adapter, with the exact
        # changed net subset. No mark, PFE or exposure profile evaluation.
        subset = tuple(row for row in receipt.assignments if row.netting_set in changed)
        credit_inputs = credit_inputs_for_assignments(
            credit=NativeCreditConfiguration(netting_sets=tuple(new_rows[key] for key in changed)),
            assignments=subset, dates=generation.exposure.raw_cube.dates,
            clock_id=generation.exposure.raw_cube.clock_id,
        )
        for key, inputs in credit_inputs.items():
            updates[key] = compute_cva_dva(generation.exposure.deflated_profiles[key], inputs)
    xva = NativeXvaResult({
        key: updates[key] if key in updates else generation.xva.by_netting_set[key]
        for key in new_rows
    })
    request = replace(previous, credit=credit)
    return _publish(
        request=request, paths=generation.paths, exposure=generation.exposure,
        xva=xva, assignments=receipt.assignments,
        source_digest=receipt.valuation_source_digest,
        runtime_identity=receipt.quantlib_runtime_identity, parent=receipt,
        changed=changed, reused=reused,
    )


__all__ = [
    "CreditOnlyXvaGeneration", "CreditOnlyXvaReceipt", "prepare_credit_only_xva",
    "assert_credit_only_source", "rerun_credit_only_xva",
]
