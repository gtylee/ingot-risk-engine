"""Resolved FX, FRA and cap/floor LGM exposure and static credit adjustment inputs."""
from __future__ import annotations

from dataclasses import dataclass, replace, field
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np
import QuantLib as ql

from ingot.adapters.product_inputs.exposure_capfloor_terms import contains_overnight_capfloor
from ingot.adapters.product_inputs.exposure_trade_partition import source_portfolio_root
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.adapters.report_inputs.exposure_linear_xva_credit_scenarios import (
    apply_xva_credit_survival_overrides,
)
from ingot.adapters.report_inputs.exposure_linear_xva_controls import (
    FUNDING_FIELDS, read_linear_xva_source_controls, requested_linear_adjustments,
    require_requested_adjustments_computed,
)
from ingot.adapters.report_inputs.exposure_linear_funding import (
    funding_adjustments, require_ordinary_one_sided_funding_scope,
    resolve_ordinary_linear_funding_views,
)
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import (
    ExposureLinearCalibratedRun, build_exposure_linear_calibrated_run,
)
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.adapters.scenario_inputs.exposure_linear_lgm_capfloor import price_exposure_lgm_capfloor
from ingot.adapters.scenario_inputs.exposure_linear_lgm_fx import price_exposure_lgm_fx
from ingot.adapters.report_inputs.exposure_linear_active_csa import build_linear_active_exposures
from ingot.adapters.report_inputs.exposure_linear_xva_source_binding import _source_binding
from ingot.adapters.scenario_inputs.ore_mpor_symmetric import OreSymmetricDefaultExposure
from ingot.errors import UnsupportedInputError
from ingot.exposure import (
    CreditInputs, DeflatedExposureProfiles, DiscountedMarkCube, NettingAssignments,
    TradeMarkCube, XvaResult, aggregate_exposures, compute_cva_dva, deflate_marks,
    numeraire_paths_from_date_path,
)


@dataclass(frozen=True, slots=True)
class ExposureLinearLgmXvaRun:
    """Configured LGM exposure, credit, funding, and active-CSA results."""

    source: ExposureLinearCalibratedRun
    raw_cube: TradeMarkCube
    discounted_cube: DiscountedMarkCube
    profiles_by_netting_set: Mapping[str, DeflatedExposureProfiles]
    profiles_by_trade: Mapping[str, DeflatedExposureProfiles]
    adjustments_by_netting_set: Mapping[str, XvaResult]
    adjustments_by_trade: Mapping[str, XvaResult]
    funding_by_netting_set: Mapping[str, Mapping[str, float]]
    funding_by_trade: Mapping[str, Mapping[str, float]]
    assignments: NettingAssignments
    credit_by_netting_set: Mapping[str, CreditInputs]
    maturity_by_trade: Mapping[str, date]
    excluded_expired_trades: tuple[str, ...]
    base_currency_discount_factors: tuple[float, ...]
    base_currency_discount_reference: str
    source_sha256: tuple[tuple[str, str], ...]
    requested_adjustments: tuple[str, ...]
    computed_adjustments: tuple[str, ...]
    unsupported_outputs: tuple[str, ...]
    credit_provenance: str
    active_exposure_by_netting_set: Mapping[str, OreSymmetricDefaultExposure] = field(default_factory=dict)
    active_collateral_adjustments_by_netting_set: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    paired_closeout_raw_cube: TradeMarkCube | None = None

    def __post_init__(self):
        require_requested_adjustments_computed(self.requested_adjustments,self.computed_adjustments)
        identity = self.source.calibrated_run.generated_paths.scenarios.identity
        if (self.raw_cube.identity != identity or self.discounted_cube.identity != identity
                or self.raw_cube.trade_ids != self.discounted_cube.trade_ids
                or self.assignments.trade_ids != self.raw_cube.trade_ids
                or set(self.maturity_by_trade) != set(self.raw_cube.trade_ids)
                or set(self.credit_by_netting_set) != set(self.assignments.netting_sets)
                or set(self.profiles_by_trade) != set(self.raw_cube.trade_ids)
                or set(self.adjustments_by_trade) != set(self.raw_cube.trade_ids)
                or set(self.profiles_by_netting_set) != set(self.assignments.netting_sets)
                or set(self.adjustments_by_netting_set) != set(self.assignments.netting_sets)
                or set(self.funding_by_netting_set) != set(self.assignments.netting_sets)
                or set(self.funding_by_trade) != set(self.raw_cube.trade_ids)
                or len(self.base_currency_discount_factors) != len(self.raw_cube.dates)):
            raise ValueError("linear XVA run does not share source identity or axes")
        closeout_cube=self.paired_closeout_raw_cube
        from ingot.adapters.report_inputs.exposure_linear_closeout_cube import (
            validate_paired_closeout_cube,
        )
        validate_paired_closeout_cube(closeout_cube,self.raw_cube,identity)
        active = dict(self.active_exposure_by_netting_set)
        collateral_adjustments = {key: MappingProxyType(dict(value)) for key, value in
                                  self.active_collateral_adjustments_by_netting_set.items()}
        net_maturities = self.netting_maturities if active else {}
        if (not set(active) <= set(self.profiles_by_netting_set)
                or any(value.profiles != self.profiles_by_netting_set[net]
                       or value.netting_set != net or value.maturity != net_maturities[net]
                       or value.identity != identity
                       or self.adjustments_by_netting_set[net] != compute_cva_dva(
                           value.profiles, self.credit_by_netting_set[net])
                       for net, value in active.items())):
            raise ValueError("active linear CSA exposure does not match its assigned source net")
        object.__setattr__(self, "active_exposure_by_netting_set", MappingProxyType(active))
        if (set(collateral_adjustments) != set(active)
                or any(set(value) != {"COLVA", "CollateralFloor"}
                       or any(not np.isfinite(amount) for amount in value.values())
                       for value in collateral_adjustments.values())):
            if active or collateral_adjustments:
                raise ValueError("active CSA collateral adjustments must match selected agreements")
        object.__setattr__(self, "active_collateral_adjustments_by_netting_set",
                           MappingProxyType(collateral_adjustments))
        for name in ("maturity_by_trade", "credit_by_netting_set", "profiles_by_netting_set", "profiles_by_trade",
                     "adjustments_by_netting_set", "adjustments_by_trade"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        for name in ("funding_by_trade", "funding_by_netting_set"):
            object.__setattr__(self, name, MappingProxyType({
                key: MappingProxyType(dict(value)) for key, value in getattr(self, name).items()
            }))


    @property
    def netting_maturities(self) -> Mapping[str, date]:
        return MappingProxyType({
            net: max(self.maturity_by_trade[key] for key, label in zip(
                self.assignments.trade_ids, self.assignments.netting_sets, strict=True) if label == net)
            for net in dict.fromkeys(self.assignments.netting_sets)
        })




def _resolve_xva_report_discount(
    assembly: ExposureMarketAssembly, *, base: str, params: Mapping[str, str],
    active_csa: bool, allow_sensitivity_base: bool,
) -> tuple[str, ql.YieldTermStructure]:
    """Resolve the initial-market discount used for ordinary XVA report factors."""
    references = {}
    for name in ("pricing", "simulation"):
        mapping = assembly.roles[name].selector.objects.get("DiscountingCurves")
        reference = mapping.values.get(base) if mapping is not None else None
        if not reference:
            raise UnsupportedInputError(f"selected {name} role has no {base} base discount curve")
        references[name] = reference
    if references["pricing"] != references["simulation"]:
        unsupported = []
        if active_csa:
            unsupported.append("active CSA")
        if ("FVA" in requested_linear_adjustments(params)
                or params.get("fvaBorrowingCurve") or params.get("fvaLendingCurve")):
            unsupported.append("funding")
        if allow_sensitivity_base or "xvaSensitivity" in assembly.report_request.active_by_name:
            unsupported.append("XVA sensitivity")
        if unsupported:
            raise UnsupportedInputError(
                f"split pricing/simulation {base} base discount curves "
                f"({references['pricing']} vs {references['simulation']}) are unsupported for "
                + ", ".join(unsupported))
    # Native ordinary PostProcess selects the simulation market. Preserve
    # the existing pricing-market context for the classic sensitivity base.
    name = "pricing" if allow_sensitivity_base else "simulation"
    reference = references[name]
    curve = assembly.available_curves.get(reference)
    if curve is None and assembly.ccs_calibration_market is not None:
        curve = assembly.ccs_calibration_market.curve_objects.get(reference)
    if curve is None:
        raise UnsupportedInputError(
            f"configured {name} {base} base discount curve unavailable: {reference}")
    return reference, curve


def build_original_exposure_linear_lgm_xva(
    ore_xml: str | Path, *, path_count: int | None = None,
    allow_sensitivity_base: bool = False,
    calibrated_source: ExposureLinearCalibratedRun | None = None,
    credit_curve_overrides: Mapping[str, object] | None = None,
    credit_survival_overrides: Mapping[str, tuple[float, ...]] | None = None,
    include_closeout_marks: bool = True,
    equity_marks: ExposureLinearPortfolioMarks | None = None,
) -> ExposureLinearLgmXvaRun:
    """Calibrate and price source marks, then net and integrate static credit.

    ``include_closeout_marks`` controls publication of paired NoLag marks.
    It may be disabled for non-CSA sensitivity states whose consumer only
    needs ordinary CVA; active CSA inputs require those paired marks.
    """
    initial_controls = read_linear_xva_source_controls(
        ore_xml, allow_sensitivity_base=allow_sensitivity_base,
        allow_one_sided_funding=True)
    if calibrated_source is None:
        source = build_exposure_linear_calibrated_run(ore_xml, path_count=path_count)
    else:
        if (not isinstance(calibrated_source, ExposureLinearCalibratedRun)
                or calibrated_source.assembly.entrypoint.resolve() != Path(ore_xml).resolve()):
            raise UnsupportedInputError("supplied calibrated market belongs to another raw entrypoint")
        source = calibrated_source
    assembly = source.assembly
    require_ordinary_one_sided_funding_scope(
        assembly, params=initial_controls.params,
        classic_sensitivity_base=allow_sensitivity_base,
        active_csa="true" in initial_controls.csa_active_flags.values())
    paths = source.calibrated_run.generated_paths.scenarios
    params, bindings, expired, counterparties, csa_path, csa_digest, active_terms = _source_binding(
        source, allow_sensitivity_base=allow_sensitivity_base,
        allow_one_sided_funding=True)
    if not isinstance(include_closeout_marks, bool):
        raise TypeError("closeout mark selection must be an explicit boolean")
    if active_terms and not include_closeout_marks:
        raise UnsupportedInputError("active CSA valuation requires paired closeout marks")
    discount_ref, curve = _resolve_xva_report_discount(
        assembly, base=paths.measure_currency, params=params,
        active_csa=bool(active_terms), allow_sensitivity_base=allow_sensitivity_base)
    products = set(assembly.product_types)
    if bool(products & {"EquityForward", "EquityOption"}) != (equity_marks is not None):
        raise UnsupportedInputError("mixed equity XVA requires its own source-bound mark partition")
    if equity_marks is not None and (active_terms or allow_sensitivity_base):
        raise UnsupportedInputError("mixed equity source XVA supports inactive CSA and no sensitivity")
    if products == {"FxForward", "FxOption"}:
        marks = price_exposure_lgm_fx(source)
    elif products == {"CapFloor"} and not contains_overnight_capfloor(source_portfolio_root(assembly)):
        marks = price_exposure_lgm_capfloor(source)
    else:
        from ingot.adapters.scenario_inputs.exposure_heterogeneous_marks import price_exposure_heterogeneous_marks
        marks = price_exposure_heterogeneous_marks(source, equity_marks=equity_marks)
    if (marks.identity != paths.identity or marks.model_spec_fingerprint != paths.model_spec_fingerprint
            or set(marks) != set(bindings) or any(np.any(marks[key]) for key in expired)):
        raise UnsupportedInputError("source conditional values do not cover exactly the live trades")
    ids = tuple(sorted(key for key in bindings if key not in expired))
    full_dates = paths.grid.calendar_dates
    closeout_grid = source.calibrated_run.generated_paths.closeout_grid
    dates = ((full_dates[0], *closeout_grid.valuation_dates)
             if closeout_grid is not None else full_dates)
    full_index = {day: index for index, day in enumerate(full_dates)}
    if any(day not in full_index for day in dates):
        raise UnsupportedInputError("source XVA valuation dates are absent from the generated market grid")
    date_indices = tuple(full_index[day] for day in dates)
    raw_cube = TradeMarkCube(
        ids, dates, np.stack([marks[key][list(date_indices)].T for key in ids]),
        paths.base_currency, paths.grid.model_clock, paths.path_ids, paths.identity,
    )
    assignments = NettingAssignments(ids, tuple(bindings[key][0] for key in ids))
    numeraire_cube = numeraire_paths_from_date_path(
        dates, paths.numeraires[paths.measure_currency][list(date_indices)],
        clock_id=paths.grid.model_clock, identity=paths.identity,
    )
    deflated = deflate_marks(raw_cube, numeraire_cube)
    stored = replace(deflated, values=np.asarray(deflated.values, dtype=np.float32))
    paired_closeout_raw_cube=None
    if params.get("calculationType") == "NoLag" and include_closeout_marks:
        from ingot.adapters.report_inputs.exposure_linear_closeout_cube import (
            build_paired_closeout_cubes,
        )
        paired_closeout_raw_cube,closeout_discounted_cube=build_paired_closeout_cubes(
            source,ids,raw_cube,numeraire_cube,full_index)
    else:
        closeout_discounted_cube=None
    quantile = float(params.get("quantile", "0.95"))
    net_profiles = aggregate_exposures(stored, assignments, quantile=quantile)
    trade_profiles = aggregate_exposures(
        stored, NettingAssignments(ids, ids), quantile=quantile)
    own = params.get("dvaName", "")
    # Native StaticCreditXvaCalculator is passed dvaName by PostProcess even
    # when the report's dva flag is N. Explicit name triggers own credit;
    # without a name, native has no own credit loss.
    obligors = tuple(sorted({*counterparties.values(), *([own] if own else [])}))
    # Ordinary and classic sensitivity XVA use simulation-market credit.
    survival, recovery, references, credit_digest = build_selected_ccs_credit(
        assembly, obligors, dates, market_role="simulation")
    survival = apply_xva_credit_survival_overrides(
        survival, dates, curve_overrides=credit_curve_overrides,
        survival_overrides=credit_survival_overrides,
    )

    def credit_input(counterparty: str):
        reference = references[counterparty]
        own_reference = references.get(own)
        return CreditInputs(
            dates, survival[reference],
            survival[own_reference] if own_reference else (1.0,) * len(dates),
            recovery[reference], recovery[own_reference] if own_reference else 0.0,
            paths.grid.model_clock, credit_digest,
        )

    credit_by_net = {net: credit_input(counterparties[net]) for net in net_profiles}
    if set(active_terms) - set(net_profiles):
        raise UnsupportedInputError("active source CSA has no live trade marks")
    net_maturities = {net: max(marks.maturity_by_trade[key] for key in ids if bindings[key][0] == net)
                      for net in net_profiles}
    active_exposures, active_collateral_adjustments = build_linear_active_exposures(
        assembly, source.calibrated_run.pricing_market, stored, assignments,
        active_terms, credit_by_net, net_maturities, quantile=quantile,
        calculation_type=params.get("calculationType", "Symmetric"),
        numeraires=paths.numeraires[paths.measure_currency][list(date_indices)].T,
        closeout_cube=closeout_discounted_cube)
    net_profiles = {net: active_exposures[net].profiles if net in active_exposures else profile
                    for net, profile in net_profiles.items()}
    net_xva = {net: compute_cva_dva(profile, credit_by_net[net])
               for net, profile in net_profiles.items()}
    trade_xva = {key: compute_cva_dva(profile, credit_by_net[bindings[key][0]])
                 for key, profile in trade_profiles.items()}
    requested = requested_linear_adjustments(params)
    computed = ("CVA", "DVA") if own else ("CVA",)
    unsupported = ["active COLVA or collateral floor", "MVA, KVA, DIM or initial margin",
                   "dynamic credit or migrated credit"]
    views = resolve_ordinary_linear_funding_views(
        assembly, params=params, identity=paths.identity, dates=dates,
        classic_sensitivity_base=allow_sensitivity_base, active_csa=bool(active_terms),
    )
    numeraires = paths.numeraires[paths.measure_currency][list(date_indices)].T

    def funding(raw_marks, counterpart):
        own_ref = references.get(own)
        return funding_adjustments(
            views=views, identity=paths.identity, dates=dates,
            signed_marks=raw_marks, numeraires=numeraires,
            counterparty_survival=survival[references[counterpart]],
            own_survival=survival[own_ref] if own_ref else (1.0,) * len(dates))

    net_funding = {net: funding(sum(marks[key][list(date_indices)].T
                                    for key in ids if bindings[key][0] == net),
                               counterparties[net]) for net in net_profiles}
    # Native funding reads the post-collateral net exposure cube. The active
    # ledger stores those values in already-deflated reporting-currency
    # coordinates, so restore the raw coordinate before using the common
    # funding kernel (which deflates exactly once).
    for net, active in active_exposures.items():
        path_exposure = np.asarray(active.stored_exposure, dtype=float).T
        if path_exposure.shape != (len(paths.path_ids), len(dates) - 1):
            raise UnsupportedInputError("active funding exposure differs from the source path axes")
        raw_active = np.concatenate((np.zeros((len(paths.path_ids), 1)),
                                     path_exposure * numeraires[:, 1:]), axis=1)
        net_funding[net] = funding(raw_active, counterparties[net])
    trade_funding = {key: funding(marks[key][list(date_indices)].T, bindings[key][1])
                     for key in ids}
    if views is not None:
        computed += FUNDING_FIELDS
    require_requested_adjustments_computed(requested,computed)
    factors = tuple(float(curve.discount(ql.Date.from_date(day))) for day in dates)
    if sha256(csa_path.read_bytes()).hexdigest() != csa_digest:
        raise UnsupportedInputError("source CSA file changed during XVA")
    assembly.assert_sources_unchanged()
    hashes = dict(assembly.source_sha256)
    hashes.update(dict(source.calibrated_run.generated_paths.source_sha256))
    hashes.update({"nettingFile": csa_digest, "creditSelection": credit_digest})
    return ExposureLinearLgmXvaRun(
        source, raw_cube, stored, net_profiles, trade_profiles,
        net_xva, trade_xva, net_funding, trade_funding, assignments, credit_by_net,
        {key: marks.maturity_by_trade[key] for key in ids}, expired, factors, discount_ref,
        tuple(sorted(hashes.items())), requested, computed, tuple(unsupported), credit_digest,
        active_exposures, active_collateral_adjustments,paired_closeout_raw_cube)
