"""Source-bound 1,000-path CCS exposure and zero-MPOR credit diagnostic."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import QuantLib as ql
import numpy as np

from ingot.adapters.market_inputs.exposure_ccs_fx_calibration import (
    build_exposure_ccs_fx_calibration_inputs, fit_exposure_ccs_fx_basket,
)
from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
    build_exposure_ccs_ir_calibration_inputs, fit_exposure_ccs_ir_basket,
)
from ingot.adapters.model_inputs.cross_asset import parse_ore_simulation_model
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import (
    ExposureCCSLgmRun, generate_exposure_ccs_calibrated_run,
)
from ingot.adapters.scenario_inputs.exposure_ccs_path_source import _source_fixings
from ingot.adapters.scenario_inputs.ore_ccs_lgm_schedule import (
    build_lgm_ccs_path_bindings, resolve_ore_fx_fixing_conventions,
)
from ingot.adapters.product_inputs.ore_ccs import _index
from ingot.errors import UnsupportedInputError
from ingot.exposure.closeout import (
    CloseoutCreditAdjustment, DeflatedCloseoutPaths, integrate_closeout_credit,
)
from ingot.exposure.kernels import (
    DiscountedMarkCube, ExposureProfiles, NettingAssignments,
    TradeMarkCube, aggregate_raw_exposures, deflate_marks,
    numeraire_paths_from_scenario,
)
from ingot.products.ccs import CCSContractBook
from ingot.adapters.scenario_inputs.exposure_ccs_diagnostic import price_original_exposure_ccs
from ingot.scenario_pricing.ccs_lgm import price_ccs_lgm_marks
from ingot.scenario_pricing.ccs_lgm_types import LgmCCSPathMarks
from ingot.adapters.report_inputs.exposure_ccs_xva_source import (
    build_selected_ccs_credit, default_increments, source_netting_contract,
)


_RUN_SCOPE = "source_ccs_lgm_zero_mpor_xva_diagnostic_not_native_parity"


@dataclass(frozen=True, slots=True)
class ExposureCCSXvaRun:
    """Configured CCS paths, raw/deflated cubes and shared exposure/credit results."""

    entrypoint: Path
    market_run: ExposureCCSLgmRun
    trade_book: CCSContractBook
    ordinary_pricing_t0_npv_eur: Mapping[str, float]
    scenario_market_cube_t0_npv_eur: Mapping[str, float]
    max_t0_ordinary_vs_cube_eur: float
    raw_marks: LgmCCSPathMarks
    raw_cube: TradeMarkCube
    discounted_cube: DiscountedMarkCube
    profiles_by_netting_set: Mapping[str, ExposureProfiles]
    profiles_by_trade: Mapping[str, ExposureProfiles]
    closeout: CloseoutCreditAdjustment
    base_currency_discount_factors: tuple[float, ...]
    base_currency_discount_reference: str
    source_sha256: tuple[tuple[str, str], ...]
    credit_provenance: str
    requested_adjustments: tuple[str, ...]
    netting_set: str
    portfolio_maturity: date
    scope: str = _RUN_SCOPE

    def __post_init__(self) -> None:
        profiles = dict(self.profiles_by_netting_set)
        trade_profiles = dict(self.profiles_by_trade)
        hashes = tuple(sorted(tuple(item) for item in self.source_sha256))
        identity = self.market_run.generated_paths.scenarios.identity
        ids = tuple(contract.trade_id for contract in self.trade_book.contracts)
        ordinary_t0 = {str(name): float(value)
                       for name, value in self.ordinary_pricing_t0_npv_eur.items()}
        cube_t0 = {str(name): float(value)
                   for name, value in self.scenario_market_cube_t0_npv_eur.items()}
        if (self.scope != _RUN_SCOPE or not ids or len(set(ids)) != len(ids)
                or set(ordinary_t0) != set(ids) or set(cube_t0) != set(ids)
                or not np.isfinite(tuple(ordinary_t0.values())).all()
                or not np.isfinite(tuple(cube_t0.values())).all()
                or not np.isfinite(self.max_t0_ordinary_vs_cube_eur)
                or self.max_t0_ordinary_vs_cube_eur < 0.0
                or not isinstance(self.raw_marks, LgmCCSPathMarks)
                or self.raw_marks.identity != identity
                or self.raw_marks.dates != self.raw_cube.dates
                or set(self.raw_marks.marks) != set(ids)
                or self.raw_cube.trade_ids != ids
                or self.discounted_cube.trade_ids != ids
                or self.raw_cube.dates != self.discounted_cube.dates
                or self.raw_cube.identity != identity or self.discounted_cube.identity != identity
                or self.closeout.identity != identity
                or set(profiles) != {self.netting_set}
                or set(trade_profiles) != set(ids)
                or self.closeout.netting_set != self.netting_set
                or not self.credit_provenance or not hashes
                or len({name for name, _ in hashes}) != len(hashes)
                or any(len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest)
                       for _, digest in hashes)
                or not self.requested_adjustments
                or not self.base_currency_discount_reference):
            raise ValueError("CCS XVA result must retain one complete source/path/netting identity")
        for value in (*profiles.values(), *trade_profiles.values()):
            if (not isinstance(value, ExposureProfiles)
                    or value.identity != identity or value.dates != self.raw_cube.dates
                    or value.currency != self.raw_cube.currency
                    or value.path_ids != self.raw_cube.path_ids):
                raise ValueError("CCS report profiles must retain the raw generated path and date axes")
        if (any(cube_t0[trade] != float(self.raw_cube.marks[index][0][0])
                for index, trade in enumerate(ids))
                or max((abs(ordinary_t0[trade] - cube_t0[trade]) for trade in ids),
                       default=0.0) != self.max_t0_ordinary_vs_cube_eur):
            raise ValueError("ordinary pricing and scenario-market cube T0 values were conflated")
        discounts = tuple(float(value) for value in self.base_currency_discount_factors)
        if (len(discounts) != len(self.raw_cube.dates)
                or any(not np.isfinite(value) or value <= 0 for value in discounts)):
            raise ValueError("CCS report discount factors must match the exact exposure date grid")
        if self.closeout.credit_provenance != self.credit_provenance:
            raise ValueError("CCS closeout adjustment must retain the selected credit provenance")
        object.__setattr__(self, "entrypoint", Path(self.entrypoint).resolve())
        object.__setattr__(self, "profiles_by_netting_set", MappingProxyType(profiles))
        object.__setattr__(self, "profiles_by_trade", MappingProxyType(trade_profiles))
        object.__setattr__(self, "source_sha256", hashes)
        object.__setattr__(self, "ordinary_pricing_t0_npv_eur", MappingProxyType(ordinary_t0))
        object.__setattr__(self, "scenario_market_cube_t0_npv_eur", MappingProxyType(cube_t0))
        object.__setattr__(self, "requested_adjustments", tuple(self.requested_adjustments))
        object.__setattr__(self, "base_currency_discount_factors", discounts)


def _source_indices(book: CCSContractBook, asof: date):
    return {coupon.index for contract in book.contracts for coupon in contract.coupons
            if coupon.index is not None and coupon.fixing_date is not None
            and coupon.fixing_date > asof and coupon.payment_date > asof}


def _build_ccs_bindings(assembly, market_run: ExposureCCSLgmRun, book: CCSContractBook):
    raw_fixings, _digest, _path = _source_fixings(assembly)
    indices = _source_indices(book, assembly.asof)
    return build_lgm_ccs_path_bindings(
        book, market_run.pricing_market,
        ibor_indices={name: _index(name) for name in indices},
        fx_conventions=resolve_ore_fx_fixing_conventions(
            assembly.source_files["conventionsFile"].read_bytes(), {"FX-ECB-EUR-USD"}),
        observed_fixings={key: value for key, value in raw_fixings.items()
                          if key[0] != "FX-ECB-EUR-USD"},
        observed_fx_fixings={key: value for key, value in raw_fixings.items()
                             if key[0] == "FX-ECB-EUR-USD"},
        source_sha256=tuple(sorted(assembly.source_sha256.items())),
    )


def _raw_cube(raw_marks, book: CCSContractBook) -> TradeMarkCube:
    ids = tuple(contract.trade_id for contract in book.contracts)
    npaths = len(raw_marks.identity.path_ids)
    values = tuple(
        tuple(tuple(float(raw_marks.marks[trade][d, p]) for d in range(len(raw_marks.dates)))
              for p in range(npaths))
        for trade in ids
    )
    return TradeMarkCube(ids, raw_marks.dates, values, raw_marks.measure_currency,
                         raw_marks.identity.day_counter, raw_marks.identity.path_ids,
                         raw_marks.identity)


def _deflated_closeout(stored: DiscountedMarkCube, netting_set: str,
                       default_dates: tuple[date, ...],
                       counterparty_probabilities, own_probabilities) -> DeflatedCloseoutPaths:
    index = {day: i for i, day in enumerate(stored.dates)}
    if (any(day not in index for day in default_dates)
            or counterparty_probabilities.identity != stored.identity
            or own_probabilities.identity != stored.identity
            or counterparty_probabilities.dates != default_dates
            or own_probabilities.dates != default_dates):
        raise UnsupportedInputError("zero-MPOR CCS default dates must match exact cube dates")
    # At zero MPOR the closeout mark is the default-date NPVCube mark itself.
    # That mark was already divided by N(t) exactly once above, so reuse this
    # immutable discounted path directly rather than introducing a second
    # numeraire conversion through the general raw-closeout adapter.
    net_values = tuple(
        tuple(sum(stored.values[t][path][index[day]]
                  for t in range(len(stored.trade_ids)))
              for path in range(len(stored.path_ids)))
        for day in default_dates
    )
    return DeflatedCloseoutPaths(
        default_dates, default_dates, default_dates, net_values, stored.currency,
        netting_set, "ccs_zero_mpor_empty_gap_ledger", (),
        "zero_mpor_no_gap_accumulation", tuple(() for _ in default_dates),
        stored.identity, counterparty_probabilities, own_probabilities,
    )


def build_original_exposure_ccs_xva(ore_xml: Path) -> ExposureCCSXvaRun:
    """Run the original configured CCS sample/path grid through generic XVA kernels.

    This bounded route accepts the source's inactive EUR CSA and 0W MPOR. All
    monthly path marks therefore close at the same exact grid date; no off-grid
    settlement cashflow enters the closeout interval. It returns a diagnostic,
    not a claim of native report or full ORE path numerical parity.
    """
    assembly = assemble_exposure_market(Path(ore_xml))
    netting_path, xva_params, book, counterparty, netting_set, netting_digest = (
        source_netting_contract(assembly))
    ccs_market = assembly.ccs_calibration_market
    if ccs_market is None:
        raise UnsupportedInputError("selected CCS source has no calibrated market closure")
    ir_inputs = build_exposure_ccs_ir_calibration_inputs(
        market=ccs_market, role=assembly.roles["lgmcalibration"].selector,
        source_files=assembly.source_files,
    )
    ir_results = {name: fit_exposure_ccs_ir_basket(basket)
                  for name, basket in ir_inputs.baskets.items()}
    if any(not result.success for result in ir_results.values()):
        raise UnsupportedInputError("one or more source-selected CCS IR baskets did not fit")
    fx_inputs = build_exposure_ccs_fx_calibration_inputs(
        market=ccs_market, source_files=assembly.source_files,
        ir_inputs=ir_inputs, ir_results=ir_results,
    )
    fx_results = {name: fit_exposure_ccs_fx_basket(basket, max_sigma=0.5)
                  for name, basket in fx_inputs.baskets.items()}
    if not fx_results or any(not result.sigma_values for result in fx_results.values()):
        raise UnsupportedInputError("one or more source-selected CCS FX baskets did not fit")
    market_run = generate_exposure_ccs_calibrated_run(
        assembly, ir_inputs, ir_results, fx_results, path_count=None,
    )
    scenarios = market_run.generated_paths.scenarios
    source_model = parse_ore_simulation_model(
        assembly.source_files["simulationFile"].read_bytes())
    configured_samples = source_model.process.samples
    if len(scenarios.path_ids) != configured_samples:
        raise UnsupportedInputError("generated CCS path count differs from simulation.xml Samples")
    if (scenarios.path_ids != tuple(range(configured_samples))
            or market_run.generated_paths.stream_seed != source_model.process.seed
            or scenarios.grid.calendar_dates[0] != assembly.asof
            or scenarios.measure != "LGM"):
        raise UnsupportedInputError("generated CCS paths differ from the configured ORE path identity")
    bindings = _build_ccs_bindings(assembly, market_run, book)
    raw_marks = price_ccs_lgm_marks(bindings)
    raw_cube = _raw_cube(raw_marks, book)
    for index, _trade in enumerate(raw_cube.trade_ids):
        t0 = np.asarray(raw_cube.marks[index], dtype=float)[:, 0]
        if not np.allclose(t0, t0[0], rtol=0.0, atol=1e-8):
            raise UnsupportedInputError("CCS time-zero NPV must be path-independent")
    deterministic = price_original_exposure_ccs(assembly.entrypoint, market=assembly)
    ordinary_t0_npvs = dict(deterministic.npv_eur)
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
    numeraires = numeraire_paths_from_scenario(scenarios, "EUR")
    discounted_cube = deflate_marks(raw_cube, numeraires)
    direct_deflation = raw_marks.deflated(market_run.pricing_market)
    for trade, values in direct_deflation.items():
        observed = np.asarray(values, dtype=float)
        cube_values = np.asarray(discounted_cube.values[raw_cube.trade_ids.index(trade)], dtype=float).T
        if not np.array_equal(observed, cube_values):
            raise UnsupportedInputError("generic exposure deflation differs from the bound native LGM numeraire")
    # Keep the closeout diagnostic's stored, deflated snapshot separate from
    # the raw exposure profiles used by the ORE report contract below.
    stored = DiscountedMarkCube(
        discounted_cube.trade_ids, discounted_cube.dates,
        tuple(tuple(tuple(value if d == 0 else float(np.float32(value))
                          for d, value in enumerate(path))
                    for path in trade)
              for trade in discounted_cube.values),
        discounted_cube.currency, discounted_cube.clock_id,
        discounted_cube.path_ids, discounted_cube.identity,
    )
    # Native exposure statistics read FloatNPVCube raw NPVs. Preserve its
    # future-date storage precision before aggregating EPE/ENE/PFE; t0 remains
    # binary64, and this raw snapshot is distinct from the closeout cube.
    stored_raw = TradeMarkCube(
        raw_cube.trade_ids, raw_cube.dates,
        tuple(tuple(tuple(value if d == 0 else float(np.float32(value))
                        for d, value in enumerate(path))
                    for path in trade)
              for trade in raw_cube.marks),
        raw_cube.currency, raw_cube.clock_id, raw_cube.path_ids, raw_cube.identity,
    )
    assignments = NettingAssignments(
        tuple(contract.trade_id for contract in book.contracts),
        tuple(netting_set for _contract in book.contracts),
    )
    net_profiles = aggregate_raw_exposures(stored_raw, assignments, quantile=0.95)
    trade_assignments = NettingAssignments(
        tuple(contract.trade_id for contract in book.contracts),
        tuple(f"Trade:{contract.trade_id}" for contract in book.contracts),
    )
    trade_groups = aggregate_raw_exposures(stored_raw, trade_assignments, quantile=0.95)
    trade_profiles = {
        contract.trade_id: trade_groups[f"Trade:{contract.trade_id}"]
        for contract in book.contracts
    }

    credit_dates = raw_cube.dates
    survival, recoveries, credit_refs, credit_provenance = build_selected_ccs_credit(
        assembly, (counterparty, "BANK"), credit_dates,
    )
    if counterparty == "BANK":
        raise UnsupportedInputError("source counterparty cannot also be the own default obligor")
    cp_ref, bank_ref = credit_refs[counterparty], credit_refs["BANK"]
    cp_increments = default_increments(
        credit_dates, survival[cp_ref], obligor=counterparty,
        role="counterparty", identity=raw_cube.identity,
    )
    own_increments = default_increments(
        credit_dates, survival[bank_ref], obligor="BANK", role="own",
        identity=raw_cube.identity,
    )
    defaults = credit_dates[1:]
    deflated_closeout = _deflated_closeout(
        stored, netting_set, defaults, cp_increments, own_increments,
    )
    adjustment = integrate_closeout_credit(
        deflated_closeout,
        counterparty_recovery=recoveries[cp_ref],
        own_recovery=recoveries[bank_ref],
    )
    adjustment = replace(adjustment, credit_provenance=credit_provenance)
    assembly.assert_sources_unchanged()
    if sha256(netting_path.read_bytes()).hexdigest() != netting_digest:
        raise UnsupportedInputError("CCS netting source changed during the run")
    source_hashes = dict(assembly.source_sha256)
    source_hashes["nettingFile"] = netting_digest
    source_hashes["creditSelection"] = credit_provenance
    requested = tuple(name.upper() for name, enabled in (
        ("cva", xva_params.get("cva") == "Y"),
        ("dva", xva_params.get("dva") == "Y"),
    ) if enabled)
    if requested != ("CVA",):
        raise UnsupportedInputError("this CCS report route expects only source-requested CVA")
    maturity = max(flow.payment_date for contract in book.contracts
                   for flow in (*contract.coupons, *contract.principal_events))
    pricing_role, simulation_role = assembly.roles["pricing"], assembly.roles["simulation"]
    price_reference = pricing_role.selector.objects["DiscountingCurves"].values.get("EUR")
    simulation_reference = simulation_role.selector.objects["DiscountingCurves"].values.get("EUR")
    base_curve = pricing_role.discount_curves.get("EUR")
    if not price_reference or price_reference != simulation_reference or base_curve is None:
        raise UnsupportedInputError(
            "CCS exposure reporting requires one shared configured EUR pricing/simulation discount role")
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
        ordinary_pricing_t0_npv_eur=ordinary_t0_npvs,
        scenario_market_cube_t0_npv_eur=cube_t0_npvs,
        max_t0_ordinary_vs_cube_eur=max_t0_difference,
        raw_marks=raw_marks,
        raw_cube=raw_cube,
        discounted_cube=stored,
        profiles_by_netting_set=net_profiles,
        profiles_by_trade=trade_profiles,
        closeout=adjustment,
        base_currency_discount_factors=discount_factors,
        base_currency_discount_reference=price_reference,
        source_sha256=tuple(sorted(source_hashes.items())),
        credit_provenance=credit_provenance,
        requested_adjustments=requested,
        netting_set=netting_set,
        portfolio_maturity=maturity,
    )


__all__ = [
    "ExposureCCSXvaRun", "build_original_exposure_ccs_xva",
]
