"""Source-bound swaps on configured CCS paths and zero-MPOR credit exposure."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql
import numpy as np

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import (
    ExposureCCSLgmRun,
)
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.scenario_inputs.active_csa_mpor_ccs import (
    _source_remuneration_ledger, build_active_csa_mpor_netting_result,
    active_collateral_adjustments,
)
from ingot.adapters.scenario_inputs.ore_mpor_symmetric import OreSymmetricDefaultExposure
from ingot.exposure.kernels import (
    CreditInputs, DiscountedMarkCube, DeflatedExposureProfiles, NettingAssignments,
    TradeMarkCube, XvaResult, aggregate_exposures, compute_cva_dva,
)
from ingot.adapters.scenario_inputs.exposure_swap_mark_run import build_calibrated_swap_marks
from ingot.adapters.scenario_inputs.exposure_swap_portfolio import ExposureSwapPortfolio
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.adapters.report_inputs.exposure_local_swap_reports import price_local_exposure_swaps
from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import price_original_exposure_ccs
from ingot.adapters.report_inputs.exposure_ccs_xva_source import (
    build_selected_ccs_credit, source_netting_contract,
)
from ingot.adapters.report_inputs.exposure_linear_funding import (
    funding_adjustments, resolve_funding_views,
)
from ingot.adapters.report_inputs.exposure_linear_xva_controls import (
    FUNDING_FIELDS,
    require_requested_adjustments_computed,
)


_RUN_SCOPE = "source_ccs_lgm_native_schema_active_or_inactive"


@dataclass(frozen=True, slots=True)
class ExposureCCSXvaRun:
    """Configured CCS/local swap paths with shared raw/deflated exposure and credit results."""

    entrypoint: Path
    market_run: ExposureCCSLgmRun
    trade_book: ExposureSwapPortfolio
    ordinary_pricing_t0_npv_base: Mapping[str, float]
    scenario_market_cube_t0_npv_base: Mapping[str, float]
    max_t0_ordinary_vs_cube_base: float
    raw_marks: ExposureLinearPortfolioMarks
    raw_cube: TradeMarkCube
    discounted_cube: DiscountedMarkCube
    profiles_by_netting_set: Mapping[str, DeflatedExposureProfiles]
    profiles_by_trade: Mapping[str, DeflatedExposureProfiles]
    assignments: NettingAssignments
    credit_by_netting_set: Mapping[str, CreditInputs]
    adjustments_by_netting_set: Mapping[str, XvaResult]
    counterparty_by_netting_set: Mapping[str, str]
    netting_maturities: Mapping[str, date]
    base_currency_discount_factors: tuple[float, ...]
    base_currency_discount_reference: str
    source_sha256: tuple[tuple[str, str], ...]
    credit_provenance: str
    requested_adjustments: tuple[str, ...]
    active_exposure_by_netting_set: Mapping[str, OreSymmetricDefaultExposure] = field(default_factory=dict)
    active_collateral_adjustments_by_netting_set: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    computed_adjustments: tuple[str, ...] = ("CVA",)
    funding_by_netting_set: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    funding_by_trade: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    scope: str = _RUN_SCOPE

    def __post_init__(self) -> None:
        profiles = dict(self.profiles_by_netting_set)
        trade_profiles = dict(self.profiles_by_trade)
        hashes = tuple(sorted(tuple(item) for item in self.source_sha256))
        identity = self.market_run.generated_paths.scenarios.identity
        ids = self.trade_book.trade_ids
        ordinary_t0 = {str(name): float(value)
                       for name, value in self.ordinary_pricing_t0_npv_base.items()}
        cube_t0 = {str(name): float(value)
                   for name, value in self.scenario_market_cube_t0_npv_base.items()}
        if (self.scope != _RUN_SCOPE or not ids or len(set(ids)) != len(ids)
                or set(ordinary_t0) != set(ids) or set(cube_t0) != set(ids)
                or not np.isfinite(tuple(ordinary_t0.values())).all()
                or not np.isfinite(tuple(cube_t0.values())).all()
                or not np.isfinite(self.max_t0_ordinary_vs_cube_base)
                or self.max_t0_ordinary_vs_cube_base < 0.0
                or not isinstance(self.raw_marks, ExposureLinearPortfolioMarks)
                or self.raw_marks.identity != identity
                or self.raw_marks.model_spec_fingerprint != self.market_run.pricing_market.paths.model_spec_fingerprint
                or dict(self.raw_marks.maturity_by_trade) != dict(self.trade_book.maturities)
                or self.raw_marks.dates != self.raw_cube.dates
                or set(self.raw_marks) != set(ids)
                or self.raw_cube.trade_ids != ids
                or self.discounted_cube.trade_ids != ids
                or self.raw_cube.dates != self.discounted_cube.dates
                or self.raw_cube.identity != identity or self.discounted_cube.identity != identity
                or self.assignments.trade_ids != ids
                or tuple(self.assignments.netting_sets) != tuple(self.trade_book.bindings[t][1] for t in ids)
                or set(profiles) != set(self.assignments.netting_sets)
                or set(trade_profiles) != set(ids)
                or set(profiles) != set(self.credit_by_netting_set)
                or set(profiles) != set(self.adjustments_by_netting_set)
                or set(profiles) != set(self.counterparty_by_netting_set)
                or set(profiles) != set(self.netting_maturities)
                or {(n, cp) for n, cp in self.counterparty_by_netting_set.items()}
                    != {(n, cp) for cp, n in self.trade_book.bindings.values()}
                or not self.credit_provenance or not hashes
                or len({name for name, _ in hashes}) != len(hashes)
                or any(len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest)
                       for _, digest in hashes)
                or not self.requested_adjustments
                or not self.base_currency_discount_reference):
            raise ValueError("CCS XVA result must retain complete source/path/netting identity")
        require_requested_adjustments_computed(self.requested_adjustments, self.computed_adjustments)
        for value in (*profiles.values(), *trade_profiles.values()):
            if (not isinstance(value, DeflatedExposureProfiles)
                    or value.identity != identity or value.dates != self.raw_cube.dates
                    or value.currency != self.raw_cube.currency
                    or value.path_ids != self.raw_cube.path_ids):
                raise ValueError("CCS report profiles must retain the raw generated path and date axes")
        if (any(cube_t0[trade] != float(self.raw_cube.marks[index][0][0])
                for index, trade in enumerate(ids))
                or max((abs(ordinary_t0[trade] - cube_t0[trade]) for trade in ids),
                       default=0.0) != self.max_t0_ordinary_vs_cube_base):
            raise ValueError("ordinary pricing and scenario-market cube T0 values were conflated")
        discounts = tuple(float(value) for value in self.base_currency_discount_factors)
        if (len(discounts) != len(self.raw_cube.dates)
                or any(not np.isfinite(value) or value <= 0 for value in discounts)):
            raise ValueError("CCS report discount factors must match the exact exposure date grid")
        for net, credit in self.credit_by_netting_set.items():
            if credit.provenance != self.credit_provenance or credit.dates != self.raw_cube.dates:
                raise ValueError("CCS credit must retain the selected source provenance and date grid")
            expected = max(self.trade_book.maturities[t] for t, ns in zip(ids,self.assignments.netting_sets) if ns == net)
            if self.netting_maturities[net] != expected:
                raise ValueError("CCS netting maturity must follow the assigned trades")
            if self.adjustments_by_netting_set[net] != compute_cva_dva(profiles[net], credit):
                raise ValueError("CCS credit adjustment differs from its bound profile")
        if not set(self.active_exposure_by_netting_set) <= set(profiles):
            raise ValueError("active exposure must belong to a source netting set")
        collateral_adjustments = {net: MappingProxyType(dict(values)) for net, values in
                                  self.active_collateral_adjustments_by_netting_set.items()}
        if (set(collateral_adjustments) != set(self.active_exposure_by_netting_set)
                or any(set(values) != {"COLVA", "CollateralFloor"}
                       or any(not np.isfinite(value) for value in values.values())
                       for values in collateral_adjustments.values())):
            if self.active_exposure_by_netting_set or collateral_adjustments:
                raise ValueError("active CSA adjustment identities differ from selected agreements")
        funding_net = {key: dict(value) for key, value in self.funding_by_netting_set.items()}
        funding_trade = {key: dict(value) for key, value in self.funding_by_trade.items()}
        if (set(funding_net) != set(profiles) or set(funding_trade) != set(ids)
                or any(set(values) - set(FUNDING_FIELDS)
                       or any(not np.isfinite(value) for value in values.values())
                       for values in (*funding_net.values(), *funding_trade.values()))):
            raise ValueError("CCS funding rows must match each source net and trade")
        for net, active in self.active_exposure_by_netting_set.items():
            if active.profiles != profiles[net]:
                raise ValueError("active collateral profile differs from reported exposure")
        object.__setattr__(self, "active_exposure_by_netting_set", MappingProxyType(dict(self.active_exposure_by_netting_set)))
        object.__setattr__(self, "active_collateral_adjustments_by_netting_set",
                           MappingProxyType(collateral_adjustments))
        for name in ("credit_by_netting_set", "adjustments_by_netting_set", "counterparty_by_netting_set", "netting_maturities"):
            object.__setattr__(self,name,MappingProxyType(dict(getattr(self,name))))
        object.__setattr__(self, "entrypoint", Path(self.entrypoint).resolve())
        object.__setattr__(self, "profiles_by_netting_set", MappingProxyType(profiles))
        object.__setattr__(self, "profiles_by_trade", MappingProxyType(trade_profiles))
        object.__setattr__(self, "source_sha256", hashes)
        object.__setattr__(self, "ordinary_pricing_t0_npv_base", MappingProxyType(ordinary_t0))
        object.__setattr__(self, "scenario_market_cube_t0_npv_base", MappingProxyType(cube_t0))
        object.__setattr__(self, "requested_adjustments", tuple(self.requested_adjustments))
        object.__setattr__(self, "computed_adjustments", tuple(self.computed_adjustments))
        object.__setattr__(self, "funding_by_netting_set", MappingProxyType({
            key: MappingProxyType(value) for key, value in funding_net.items()}))
        object.__setattr__(self, "funding_by_trade", MappingProxyType({
            key: MappingProxyType(value) for key, value in funding_trade.items()}))
        object.__setattr__(self, "base_currency_discount_factors", discounts)




def build_original_exposure_ccs_xva(
    ore_xml: Path, *, market: ExposureMarketAssembly | None = None,
    path_batch_size: int | None = None,
    scenario_backend: str = "numpy",
) -> ExposureCCSXvaRun:
    """Run the original configured CCS sample/path grid through generic XVA kernels.

    This bounded route accepts inactive CSAs with zero MPOR and scoped active
    Symmetric stored-default-cube CSA profiles. It returns a diagnostic,
    not a claim of native report or full ORE path numerical parity. Path
    batching bounds the pricing slab (not the fully materialized outputs),
    preserves the full source simulation, and aggregates all samples together.
    ``path_batch_size`` is an optional execution-only override of the adaptive
    default; it never changes the configured sample count or path IDs.
    """
    assembly = market or assemble_exposure_market(Path(ore_xml))
    if assembly.entrypoint != Path(ore_xml).resolve():
        raise UnsupportedInputError("CCS market assembly differs from source entrypoint")
    assembly.assert_sources_unchanged()
    source = source_netting_contract(assembly)
    book, xva_params = source.book, source.params
    if scenario_backend == "torch-cpu" and source.active_terms:
        raise UnsupportedInputError("Torch source swap route supports inactive CSA only")
    market_run, raw_marks, raw_cube, stored = build_calibrated_swap_marks(
        assembly, book, path_batch_size=path_batch_size, scenario_backend=scenario_backend)
    if raw_cube.currency != xva_params["baseCurrency"]:
        raise UnsupportedInputError("CCS XVA reporting currency differs from configured model measure")
    deterministic = price_original_exposure_ccs(assembly.entrypoint, market=assembly, book=book.cross_currency)
    local_reports = price_local_exposure_swaps(assembly, book.ordinary)
    ordinary_t0_npvs = {**deterministic.npv_base, **{r.trade_id: r.npv_base for r in local_reports.npv}}
    if set(ordinary_t0_npvs) != set(raw_cube.trade_ids):
        raise UnsupportedInputError("CCS deterministic and pathwise time-zero trades differ")
    cube_t0_npvs = {
        trade: float(raw_cube.marks[index][0][0])
        for index, trade in enumerate(raw_cube.trade_ids)
    }
    max_t0_difference = max(
        abs(ordinary_t0_npvs[trade] - cube_t0_npvs[trade])
        for trade in raw_cube.trade_ids
    )
    assignments = NettingAssignments(book.trade_ids, tuple(book.bindings[t][1] for t in book.trade_ids))
    quantile = float(xva_params.get("quantile", "0.95"))
    net_profiles = aggregate_exposures(stored, assignments, quantile=quantile)
    trade_profiles = aggregate_exposures(stored, NettingAssignments(book.trade_ids, book.trade_ids),
                                         quantile=quantile)
    credit_dates = raw_cube.dates
    obligors = set(source.counterparty_by_netting_set.values())
    own_obligor = xva_params.get("dvaName", "")
    if own_obligor:
        obligors.add(own_obligor)
    survival, recoveries, credit_refs, credit_provenance = build_selected_ccs_credit(
        assembly, tuple(sorted(obligors)), credit_dates)
    credit_by_netting = {
        net: CreditInputs(credit_dates, survival[credit_refs[cp]],
                          survival[credit_refs[own_obligor]] if own_obligor else (1.0,) * len(credit_dates),
                          recoveries[credit_refs[cp]], recoveries[credit_refs[own_obligor]] if own_obligor else 0.0,
                          raw_cube.clock_id, credit_provenance)
        for net, cp in source.counterparty_by_netting_set.items()
    }
    active_exposures = {}
    collateral_adjustments = {}
    history = load_exposure_fixings(assembly) if source.active_terms else {}
    for net, terms in source.active_terms.items():
        ledger = _source_remuneration_ledger(market_run.pricing_market, terms,
            historical_fixings=history, asof=assembly.asof,
            source_hashes=tuple(sorted(assembly.source_sha256.items())))
        maturity = max(book.maturities[t] for t in book.trade_ids if book.bindings[t][1] == net)
        active = build_active_csa_mpor_netting_result(stored, assignments, terms, ledger,
            credit_by_netting[net], maturity=maturity, quantile=quantile,
            calculation_type=xva_params["calculationType"]).exposure
        active_exposures[net] = active
        collateral_adjustments[net] = active_collateral_adjustments(
            active, terms, ledger,
            market_run.generated_paths.scenarios.numeraires[raw_cube.currency].T)
        net_profiles[net] = active.profiles
    adjustment_by_netting = {net: compute_cva_dva(profile, credit_by_netting[net])
                             for net, profile in net_profiles.items()}
    maturities = {net: max(book.maturities[t] for t in book.trade_ids if book.bindings[t][1] == net)
                  for net in net_profiles}
    assembly.assert_sources_unchanged()
    if sha256(source.path.read_bytes()).hexdigest() != source.sha256:
        raise UnsupportedInputError("CCS netting source changed during the run")
    source_hashes = dict(assembly.source_sha256)
    source_hashes["nettingFile"] = source.sha256
    source_hashes["creditSelection"] = credit_provenance
    requested = tuple(name.upper() for name, enabled in (
        ("cva", xva_params.get("cva") == "Y"),
        ("dva", xva_params.get("dva") == "Y"),
        ("fva", xva_params.get("fva") == "Y"),
    ) if enabled)
    views = resolve_funding_views(assembly, params=xva_params,
                                  identity=market_run.generated_paths.scenarios.identity,
                                  dates=raw_cube.dates)
    numeraires = market_run.generated_paths.scenarios.numeraires[raw_cube.currency].T
    def funding(signed_marks, net):
        cp = source.counterparty_by_netting_set[net]
        return funding_adjustments(
            views=views, identity=market_run.generated_paths.scenarios.identity,
            dates=raw_cube.dates, signed_marks=signed_marks, numeraires=numeraires,
            counterparty_survival=survival[credit_refs[cp]],
            own_survival=survival[credit_refs[own_obligor]] if own_obligor else (1.0,) * len(credit_dates))

    funding_by_net = {}
    for net in net_profiles:
        members = [i for i, label in enumerate(assignments.netting_sets) if label == net]
        if net in active_exposures:
            exposure = np.asarray(active_exposures[net].stored_exposure, dtype=float).T
            net_marks = np.concatenate((np.zeros((len(raw_cube.path_ids), 1)),
                                        exposure * numeraires[:, 1:]), axis=1)
        else:
            net_marks = np.sum(np.asarray([raw_cube.marks[i] for i in members]), axis=0)
        funding_by_net[net] = funding(net_marks, net)
    funding_by_trade = {
        trade: funding(np.asarray(raw_cube.marks[index]), assignments.netting_sets[index])
        for index, trade in enumerate(raw_cube.trade_ids)
    }
    computed = ("CVA", *(('DVA',) if own_obligor else ()), *(FUNDING_FIELDS if views is not None else ()))
    require_requested_adjustments_computed(requested, computed)
    base = raw_cube.currency
    pricing_role, simulation_role = assembly.roles["pricing"], assembly.roles["simulation"]
    price_reference = pricing_role.selector.objects["DiscountingCurves"].values.get(base)
    simulation_reference = simulation_role.selector.objects["DiscountingCurves"].values.get(base)
    base_curve = pricing_role.discount_curves.get(base)
    if not price_reference or price_reference != simulation_reference or base_curve is None:
        raise UnsupportedInputError(
            "CCS exposure reporting requires one shared configured base-currency pricing/simulation discount role")
    if base_curve.referenceDate() != ql.Date(assembly.asof.day, assembly.asof.month, assembly.asof.year):
        raise UnsupportedInputError("selected CCS report discount curve has the wrong reference date")
    discount_factors = tuple(
        float(base_curve.discount(ql.Date(day.day, day.month, day.year),
                                  bool(base_curve.allowsExtrapolation())))
        for day in raw_cube.dates
    )
    return ExposureCCSXvaRun(
        entrypoint=assembly.entrypoint,
        market_run=market_run,
        trade_book=book,
        ordinary_pricing_t0_npv_base=ordinary_t0_npvs,
        scenario_market_cube_t0_npv_base=cube_t0_npvs,
        max_t0_ordinary_vs_cube_base=max_t0_difference,
        raw_marks=raw_marks,
        raw_cube=raw_cube,
        discounted_cube=stored,
        profiles_by_netting_set=net_profiles,
        profiles_by_trade=trade_profiles,
        assignments=assignments,
        credit_by_netting_set=credit_by_netting,
        adjustments_by_netting_set=adjustment_by_netting,
        counterparty_by_netting_set=source.counterparty_by_netting_set,
        netting_maturities=maturities,
        base_currency_discount_factors=discount_factors,
        base_currency_discount_reference=price_reference,
        source_sha256=tuple(sorted(source_hashes.items())),
        credit_provenance=credit_provenance,
        requested_adjustments=requested,
        active_exposure_by_netting_set=active_exposures,
        active_collateral_adjustments_by_netting_set=collateral_adjustments,
        computed_adjustments=computed,
        funding_by_netting_set=funding_by_net,
        funding_by_trade=funding_by_trade,
    )


__all__ = [
    "ExposureCCSXvaRun", "build_original_exposure_ccs_xva",
]
