"""Native exact-grid bilateral cash CSA, symmetric MPOR and funding analytics.

This is a distinct native postprocessing route. The reporting-currency raw
trade cube is netted legally, settled VM is subtracted, and the resulting
credit/funding exposure is deflated once by the default-date numeraire.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from math import floor, isfinite
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.collateral.margin import target_collateral
from ingot.collateral.margin_types import CsaTerms, MarginEventSchedule
from ingot.collateral.closeout_types import CloseoutSchedule
from ingot.collateral.symmetric import symmetric_mpor_from_raw_marks, deflate_symmetric_mpor_paths
from ingot.collateral.symmetric_types import MporCloseoutHorizon, DeflatedSymmetricMporPaths
from ingot.curve_views import ContinuousCurveView, curve_fingerprint
from ingot.domain.native_analytics import NativeExposureResult, NativeXvaResult
from ingot.exposure.kernels import ExposureProfiles, DeflatedExposureProfiles, compute_cva_dva, numeraire_paths_from_scenario
from ingot.exposure.native import (
    CounterpartyMarkAssignment, netting_assignments, credit_inputs_for_assignments,
)
from ingot.funding.kernel import FundingResult, calculate_funding
from ingot.market.native_scenario_curves import NativeScenarioCurve
from ingot.market.native_inputs import DatedCurve
from ingot.native_cross_currency import CrossCurrencyLgmRequest, run_cross_currency_lgm


@dataclass(frozen=True, slots=True, kw_only=True)
class NativeCsa:
    """Same-reporting-currency cash VM, bilateral thresholds and exact calls.

    The user supplies explicit calendar call dates and a separate MPOR horizon.
    Opening VM defaults to the immediate threshold/MTA-adjusted initial mark;
    pass an explicit signed balance (including zero) to override.
    """
    netting_set: str
    terms: CsaTerms
    call_dates: tuple[date, ...]
    mpor: MporCloseoutHorizon
    initial_vm: float | None = None

    def __post_init__(self):
        dates = tuple(self.call_dates)
        if not isinstance(self.netting_set, str) or not self.netting_set.strip():
            raise ValueError("CSA requires a named legal netting set")
        if not isinstance(self.terms, CsaTerms) or not isinstance(self.mpor, MporCloseoutHorizon):
            raise TypeError("typed cash CSA terms and MPOR horizon required")
        if (any(type(d) is not date for d in dates) or
                any(a >= b for a, b in zip(dates, dates[1:]))):
            raise ValueError("CSA call dates must be ordered exact calendar dates")
        if self.initial_vm is not None and (isinstance(self.initial_vm, bool)
                or not isfinite(float(self.initial_vm))):
            raise ValueError("opening VM must be a finite signed cash balance")
        object.__setattr__(self, "call_dates", dates)


@dataclass(frozen=True, slots=True, kw_only=True)
class NativeCollateralConfiguration:
    """Explicit CSAs and optional pair of named reporting-currency funding curves."""
    csas: tuple[NativeCsa, ...]
    borrowing_curve_id: str | None = None
    lending_curve_id: str | None = None

    def __post_init__(self):
        csas = tuple(self.csas)
        if (not csas or any(not isinstance(row, NativeCsa) for row in csas)
                or len(csas) != len({row.netting_set for row in csas})):
            raise ValueError("one explicit CSA per selected legal netting set")
        if (self.borrowing_curve_id is None) != (self.lending_curve_id is None):
            raise ValueError("funding requires both borrowing and lending curve IDs")
        if any(not isinstance(v, str) or not v.strip()
               for v in (self.borrowing_curve_id, self.lending_curve_id) if v is not None):
            raise ValueError("funding curves require explicit non-empty IDs")
        object.__setattr__(self, "csas", csas)


@dataclass(frozen=True, slots=True)
class NativeCollateralResult:
    """Raw/deflated residual profiles, collateral receipts and bilateral XVA."""
    collateral: Mapping[str, DeflatedSymmetricMporPaths]
    raw_profiles: Mapping[str, ExposureProfiles]
    deflated_profiles: Mapping[str, DeflatedExposureProfiles]
    xva: NativeXvaResult
    uncollateralized_xva: NativeXvaResult
    funding_by_netting_set: Mapping[str, FundingResult]
    funding_curve_sources: Mapping[str, str]
    source_receipt: str

    def __post_init__(self):
        if len(self.source_receipt) != 64 or any(c not in "0123456789abcdef" for c in self.source_receipt):
            raise ValueError("collateral result requires a source receipt digest")
        nets = set(self.raw_profiles)
        if (nets != set(self.deflated_profiles) or nets != set(self.xva.by_netting_set)
                or nets != set(self.uncollateralized_xva.by_netting_set)
                or not set(self.collateral) <= nets
                or (self.funding_by_netting_set and set(self.funding_by_netting_set) != nets)):
            raise ValueError("collateral result must bind matching legal net scopes")
        for field in ("collateral", "raw_profiles", "deflated_profiles", "funding_by_netting_set",
                      "funding_curve_sources"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))

    @property
    def fva(self) -> float | None:
        return (sum(row.fva for row in self.funding_by_netting_set.values())
                if self.funding_by_netting_set else None)


def collateral_observation_grid(default_dates, config: NativeCollateralConfiguration) -> tuple[date, ...]:
    """Union exact default, call, settlement and closeout dates before path generation."""
    if not isinstance(config, NativeCollateralConfiguration):
        raise TypeError("typed native collateral configuration required")
    defaults = tuple(default_dates)
    if (len(defaults) < 2 or any(type(d) is not date for d in defaults)
            or any(a >= b for a, b in zip(defaults, defaults[1:]))):
        raise ValueError("collateral assessment dates must strictly increase from asof")
    dates = set(defaults)
    for csa in config.csas:
        if any(not defaults[0] < call <= defaults[-1] for call in csa.call_dates):
            raise ValueError("CSA calls must occur after asof and on or before the final assessment")
        dates.update(csa.call_dates)
        dates.update(day + timedelta(days=csa.terms.settlement_lag_days) for day in csa.call_dates)
        dates.update(csa.mpor.closeout_date(day) for day in defaults)
    return tuple(sorted(dates))


def _funding_curves(request, dates, paths, config):
    clock = paths.identity.day_counter
    if config.borrowing_curve_id is None:
        return {}, {}
    currency = request.context.base_currency
    selected = {"ois": request.market_configuration.discount_curves[currency],
                "borrow": config.borrowing_curve_id, "lend": config.lending_curve_id}
    sources = {curve.curve_id: curve for curve in request.market.curves}
    views, receipts = {}, {}
    for role, key in selected.items():
        row = sources.get(key)
        if not isinstance(row, DatedCurve) or row.currency != currency:
            raise ValueError("funding curves must exist in the reporting currency")
        source = row.resolve(request.context.asof)
        curve = NativeScenarioCurve(source, clock, dates[-1])
        if role == "ois":
            # The OIS funding base must be the actual simulated domestic curve,
            # not a different source sharing the same name and calendar.
            curve = NativeScenarioCurve(source, clock, paths.grid.calendar_dates[-1])
            fingerprint = curve_fingerprint(curve, paths.grid.calendar_dates, paths.grid.model_times)
            if paths.curve_fingerprints.get(key) != fingerprint:
                raise ValueError("funding OIS curve differs from the bound native scenario source")
        views[role] = ContinuousCurveView(
            curve.reference_date, clock, curve.interpolation, curve.horizon,
            curve.provenance, curve.time_from_date, curve.discount,
            curve.interpolation_knots, curve.extrapolation_policy)
        receipts[role] = source.source_identity
    return views, receipts


def _profile(cls, values, dates, cube, quantile):
    rank = floor(quantile * (len(cube.path_ids) - 1) + .5)
    return cls(dates, np.maximum(values, 0.).mean(axis=0),
               np.maximum(-values, 0.).mean(axis=0),
               np.maximum(np.partition(values, rank, axis=0)[rank], 0.),
               cube.currency, cube.clock_id, cube.path_ids, cube.identity)


def collateral_xva_from_native_paths(*, paths, exposure: NativeExposureResult,
                                    assignments: tuple[CounterpartyMarkAssignment, ...],
                                    credit, request, config: NativeCollateralConfiguration,
                                    default_dates: tuple[date, ...]) -> NativeCollateralResult:
    """Consume an exact native raw mark receipt; no interpolation or second deflation.

    CSA netting sets are selected explicitly; all others remain uncollateralized.
    The caller-supplied default grid is independent of extra contractual events.
    """
    if not isinstance(config, NativeCollateralConfiguration) or not isinstance(exposure, NativeExposureResult):
        raise TypeError("typed native exposure and collateral configuration required")
    cube = exposure.raw_cube
    if (cube.identity != paths.identity or cube.dates != tuple(paths.grid.calendar_dates)
            or netting_assignments(assignments) != exposure.assignments
            or cube.currency != request.context.base_currency):
        raise ValueError("collateral requires identical scenario, grid, currency and legal assignment")
    dates = tuple(default_dates)
    required = collateral_observation_grid(dates, config)
    if not set(required) <= set(cube.dates) or dates[0] != cube.dates[0]:
        raise ValueError("collateral assessment/call/settlement/closeout dates must exist on raw grid")
    if set(row.netting_set for row in config.csas) - set(exposure.assignments.netting_sets):
        raise ValueError("CSA must name an existing legal netting set")
    if any(row.terms.currency != cube.currency for row in config.csas):
        raise ValueError("native CSA requires same-reporting-currency cash collateral")
    credits = credit_inputs_for_assignments(credit=credit, assignments=assignments,
                                           dates=dates, clock_id=cube.clock_id)
    views, receipts = _funding_curves(request, dates, paths, config)
    indices = [cube.dates.index(day) for day in dates]
    num = numeraire_paths_from_scenario(paths, cube.currency)
    nums = np.asarray(num.values.array)[:, indices]
    csa_by_net = {row.netting_set: row for row in config.csas}
    collateral, raw_profiles, deflated_profiles, xva, baseline, funding = {}, {}, {}, {}, {}, {}
    for net, row in credits.items():
        selected = [i for i, n in enumerate(exposure.assignments.netting_sets) if n == net]
        gross = cube.marks.array[selected].sum(axis=0)
        baseline[net] = compute_cva_dva(
            _profile(DeflatedExposureProfiles, gross[:, indices] / nums, dates, cube,
                     request.scenario.pfe_quantile), row)
        if net in csa_by_net:
            csa = csa_by_net[net]
            opening = csa.initial_vm
            if opening is None:
                if not np.allclose(gross[:, 0], gross[0, 0], rtol=0., atol=1e-8):
                    raise ValueError("automatic opening VM requires deterministic t0 mark")
                opening = target_collateral(float(gross[0, 0]), csa.terms)
                if abs(opening) < csa.terms.minimum_transfer_amount:
                    opening = 0.
            raw = symmetric_mpor_from_raw_marks(
                cube, exposure.assignments, net,
                MarginEventSchedule(cube.dates, csa.call_dates),
                CloseoutSchedule(dates, tuple(csa.mpor.closeout_date(day) for day in dates)),
                csa.mpor, csa.terms, expected_identity=cube.identity,
                initial_vm=opening, cashflow_mode="BothPay")
            deflated = deflate_symmetric_mpor_paths(raw, num)
            collateral[net] = deflated
            marks = np.asarray(raw.raw_exposure).T
            disco = np.asarray(deflated.deflated_exposure).T
        else:
            marks = gross[:, indices]
            disco = marks / nums
        raw_profiles[net] = _profile(ExposureProfiles, marks, dates, cube, request.scenario.pfe_quantile)
        deflated_profiles[net] = _profile(DeflatedExposureProfiles, disco, dates, cube,
                                          request.scenario.pfe_quantile)
        xva[net] = compute_cva_dva(deflated_profiles[net], row)
        if views:
            funding[net] = calculate_funding(
                identity=cube.identity, marks_identity=cube.identity,
                numeraire_identity=num.identity, dates=dates, path_ids=cube.path_ids,
                signed_marks=marks, numeraires=nums, ois_curve=views["ois"],
                borrow_curve=views["borrow"], lend_curve=views["lend"],
                counterparty_survival=row.counterparty_survival, own_survival=row.own_survival)
    payload = repr((cube.identity, cube.trade_ids, cube.marks.payload_fingerprint,
                    paths.array_fingerprint, assignments, dates, config, credit,
                    tuple(sorted(receipts.items())), request.scenario.pfe_quantile))
    receipt = sha256(payload.encode()).hexdigest()
    return NativeCollateralResult(collateral, raw_profiles, deflated_profiles,
                                  NativeXvaResult(xva), NativeXvaResult(baseline), funding, receipts, receipt)


def run_cross_currency_collateral_xva(request: CrossCurrencyLgmRequest,
                                     config: NativeCollateralConfiguration):
    """Run one native multicurrency market/pricing, then explicit cash-CSA postprocessing."""
    if not isinstance(request, CrossCurrencyLgmRequest):
        raise TypeError("typed multicurrency native request required")
    dates = request.scenario.observation_dates
    if request.settings.include_settlement_date_flows:
        raise ValueError("native collateral requires ex-payment mark convention")
    if not isinstance(config, NativeCollateralConfiguration):
        raise TypeError("typed native collateral configuration required")
    if set(row.netting_set for row in config.csas) - {t.netting_set for t in request.portfolio.trades}:
        raise ValueError("CSA must name an existing legal netting set")
    if any(row.terms.currency != request.context.base_currency for row in config.csas):
        raise ValueError("native CSA requires same-reporting-currency cash collateral")
    grid = collateral_observation_grid(dates, config)
    expanded = replace(request, scenario=replace(request.scenario, observation_dates=grid))
    paths, exposure, _expanded_xva = run_cross_currency_lgm(expanded)
    assignments = tuple(CounterpartyMarkAssignment(trade_id=t.trade_id, netting_set=t.netting_set, counterparty=t.counterparty)
                        for t in request.portfolio.trades)
    result = collateral_xva_from_native_paths(paths=paths, exposure=exposure,
        assignments=assignments, credit=request.credit, request=request, config=config,
        default_dates=dates)
    return paths, exposure, result.uncollateralized_xva, result
