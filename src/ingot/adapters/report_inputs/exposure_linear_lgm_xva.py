"""Resolved FX, FRA and cap/floor LGM exposure and static credit adjustment inputs."""
from __future__ import annotations

from dataclasses import dataclass, replace, field
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.adapters.report_inputs.exposure_linear_xva_credit_scenarios import (
    apply_xva_credit_survival_overrides,
)
from ingot.adapters.report_inputs.exposure_fx_source import _source_fx_options
from ingot.adapters.report_inputs.exposure_fx_types import ExposureFxAdditionalResultsError
from ingot.adapters.report_inputs.exposure_linear_xva_controls import (
    FUNDING_FIELDS, read_linear_xva_source_controls, requested_linear_adjustments,
    require_requested_adjustments_computed,
)
from ingot.adapters.report_inputs.exposure_linear_funding import (
    funding_adjustments, resolve_funding_views,
)
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import (
    ExposureLinearCalibratedRun, build_exposure_linear_calibrated_run,
)
from ingot.adapters.scenario_inputs.exposure_linear_lgm_capfloor import price_exposure_lgm_capfloor
from ingot.adapters.scenario_inputs.exposure_linear_lgm_fx import price_exposure_lgm_fx
from ingot.adapters.report_inputs.exposure_linear_active_csa import (
    select_linear_active_terms, build_linear_active_exposures,
)
from ingot.adapters.scenario_inputs.ore_mpor_symmetric import OreSymmetricDefaultExposure
from ingot.domain import RunRequest, ValuationContext
from ingot.errors import UnsupportedInputError
from ingot.exposure import (
    CreditInputs, DeflatedExposureProfiles, DiscountedMarkCube, NettingAssignments,
    TradeMarkCube, XvaResult, aggregate_exposures, compute_cva_dva, deflate_marks,
    numeraire_paths_from_date_path,
)


@dataclass(frozen=True, slots=True)
class ExposureLinearLgmXvaRun:
    """Original configured market, native-storage deflated cube and credit result.

    The retained IR/FX model supports inactive static credit and configured
    active-CSA exposure/XVA with native no-allocation or Symmetric Marginal
    trade allocation. Initial-margin adjustments remain unsupported.
    """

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


def _source_binding(source: ExposureLinearCalibratedRun, *, allow_sensitivity_base: bool = False):
    assembly = source.assembly
    market = source.calibrated_run.pricing_market
    controls=read_linear_xva_source_controls(
        assembly.entrypoint, allow_sensitivity_base=allow_sensitivity_base)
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
    active_terms = select_linear_active_terms(
        assembly, controls, cp_by_net,
        closeout_grid=source.calibrated_run.generated_paths.closeout_grid,
    )
    return params, bindings, tuple(expired), cp_by_net, path, controls.csa_digest, active_terms


def build_original_exposure_linear_lgm_xva(
    ore_xml: str | Path, *, path_count: int | None = None,
    allow_sensitivity_base: bool = False,
    calibrated_source: ExposureLinearCalibratedRun | None = None,
    credit_curve_overrides: Mapping[str, object] | None = None,
    credit_survival_overrides: Mapping[str, tuple[float, ...]] | None = None,
) -> ExposureLinearLgmXvaRun:
    """Calibrate and price source FX/FRA/CapFloor, then net and integrate static credit."""
    read_linear_xva_source_controls(ore_xml, allow_sensitivity_base=allow_sensitivity_base)
    if calibrated_source is None:
        source = build_exposure_linear_calibrated_run(ore_xml, path_count=path_count)
    else:
        if (not isinstance(calibrated_source, ExposureLinearCalibratedRun)
                or calibrated_source.assembly.entrypoint.resolve() != Path(ore_xml).resolve()):
            raise UnsupportedInputError("supplied calibrated market belongs to another raw entrypoint")
        source = calibrated_source
    assembly = source.assembly
    paths = source.calibrated_run.generated_paths.scenarios
    params, bindings, expired, counterparties, csa_path, csa_digest, active_terms = _source_binding(
        source, allow_sensitivity_base=allow_sensitivity_base)
    products = set(assembly.product_types)
    if products == {"FxForward", "FxOption"}:
        marks = price_exposure_lgm_fx(source)
    elif products == {"CapFloor"}:
        marks = price_exposure_lgm_capfloor(source)
    else:
        from ingot.adapters.scenario_inputs.exposure_heterogeneous_marks import price_exposure_heterogeneous_marks
        marks = price_exposure_heterogeneous_marks(source)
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
    if params.get("calculationType") == "NoLag":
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
    survival, recovery, references, credit_digest = build_selected_ccs_credit(
        assembly, obligors, dates)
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
    views = resolve_funding_views(assembly, params=params, identity=paths.identity, dates=dates)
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
    base = paths.measure_currency
    role = assembly.roles["pricing"]
    discount_ref = role.selector.objects["DiscountingCurves"].values.get(base)
    if discount_ref != assembly.roles["simulation"].selector.objects["DiscountingCurves"].values.get(base):
        raise UnsupportedInputError("exposure report needs shared pricing and simulation discount role")
    curve = assembly.available_curves.get(discount_ref)
    if curve is None:
        curve = assembly.ccs_calibration_market.curve_objects.get(discount_ref)
    if curve is None:
        raise UnsupportedInputError("configured base discount curve unavailable")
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


def build_classic_xva_sensitivity_base(
    ore_xml: str | Path, *, path_count: int | None = None,
    calibrated_source: ExposureLinearCalibratedRun | None = None,
    credit_curve_overrides: Mapping[str, object] | None = None,
    credit_survival_overrides: Mapping[str, tuple[float, ...]] | None = None,
) -> ExposureLinearLgmXvaRun:
    """Price the ordinary inactive-CSA XVA settings backing xvaSensitivity."""
    return build_original_exposure_linear_lgm_xva(
        ore_xml, path_count=path_count, allow_sensitivity_base=True,
        calibrated_source=calibrated_source,
        credit_curve_overrides=credit_curve_overrides,
        credit_survival_overrides=credit_survival_overrides,
    )
