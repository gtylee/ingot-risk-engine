"""Compose conditional IRS and CCS marks in one source-configured LGM market."""
from __future__ import annotations

from datetime import date

import numpy as np

from ingot.adapters.scenario_inputs.exposure_ccs_calibrated_paths import ExposureCCSLgmRun
from ingot.adapters.scenario_inputs.exposure_ccs_path_source import _source_fixings
from ingot.adapters.scenario_inputs.ore_ccs_lgm_schedule import (
    build_lgm_ccs_path_bindings, resolve_ore_fx_fixing_conventions,
)
from ingot.adapters.product_inputs.ore_ccs import _index
from ingot.adapters.scenario_inputs.exposure_swap_portfolio import ExposureSwapPortfolio
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import TradeMarkCube
from ingot.products.ccs import CCSContractBook
from ingot.scenario_pricing.ccs_lgm import price_ccs_lgm_marks
from ingot.scenario_pricing.fixing_treatment import AsOfFixingTreatment
from ingot.scenario_pricing.lgm_swap_paths import build_lgm_swap_path_bindings, price_lgm_swap_path_marks
from ingot.scenario_pricing.ccs_lgm_types import source_fx_fixing_pairs


def _source_indices(book: CCSContractBook, asof: date):
    return {coupon.index for contract in book.contracts for coupon in contract.coupons
            if coupon.index is not None and coupon.fixing_date is not None
            and coupon.fixing_date >= asof and coupon.payment_date > asof}


def _build_ccs_bindings(assembly, market_run: ExposureCCSLgmRun, book: CCSContractBook):
    raw_fixings, _digest, _path = _source_fixings(assembly, book)
    indices = _source_indices(book, assembly.asof)
    quotes = source_fx_fixing_pairs(book, assembly.asof)
    fx_indices = {name for name, day in quotes}
    future_fx = {name for name, day in quotes if day >= assembly.asof}
    return build_lgm_ccs_path_bindings(
        book, market_run.pricing_market,
        ibor_indices={name: _index(name) for name in indices},
        fx_conventions=resolve_ore_fx_fixing_conventions(
            assembly.source_files["conventionsFile"].read_bytes(), future_fx) if future_fx else {},
        observed_fixings={key: value for key, value in raw_fixings.items()
                          if key[0] not in fx_indices},
        observed_fx_fixings={key: value for key, value in raw_fixings.items()
                             if key[0] in fx_indices},
        source_sha256=tuple(sorted(assembly.source_sha256.items())),
        asof_fixing_treatment=AsOfFixingTreatment.ORE_UPDATE_INTERVAL,
    )


def source_bound_ccs_path_bindings(assembly, market_run: ExposureCCSLgmRun,
                                   book: CCSContractBook):
    """Resolve exact source CCS cashflows and market identity for any backend."""
    assembly.assert_sources_unchanged()
    hashes = dict(market_run.generated_paths.source_sha256)
    if (book.source_sha256 != assembly.source_sha256["portfolioFile"]
            or book.fx_convention_sha256 != assembly.source_sha256["conventionsFile"]
            or any(hashes.get(f"market:{key}") != digest for key,digest in assembly.source_sha256.items())):
        raise UnsupportedInputError("CCS partition and calibrated market source identities differ")
    return _build_ccs_bindings(assembly, market_run, book)


def price_exposure_ccs_partition(assembly, market_run: ExposureCCSLgmRun,
                                 book: CCSContractBook, *, include_payment_date: bool = False) -> ExposureLinearPortfolioMarks:
    """Price selected reset/principal/coupon economics on the SAME calibrated paths."""
    ccs = price_ccs_lgm_marks(source_bound_ccs_path_bindings(assembly, market_run, book),
                              include_payment_date=include_payment_date)
    maturities = {contract.trade_id: max(flow.payment_date for flow in
                  (*contract.coupons, *contract.principal_events)) for contract in book.contracts}
    assembly.assert_sources_unchanged()
    return ExposureLinearPortfolioMarks(ccs.marks, maturities, ccs.dates,
                                        ccs.identity, ccs.model_spec_fingerprint)


def price_portfolio_marks(assembly, market_run, book: ExposureSwapPortfolio, *,
                          include_payment_date: bool = False):
    market = market_run.pricing_market
    ccs = price_exposure_ccs_partition(assembly, market_run, book.cross_currency,
                                       include_payment_date=include_payment_date)
    values = dict(ccs.values_by_trade)
    if book.ordinary is not None:
        source = book.ordinary
        active = tuple(f for f in source.cashflows
                       if f.index is not None and f.pay_date > assembly.asof)
        local = price_lgm_swap_path_marks(build_lgm_swap_path_bindings(
            source.cashflows, market,
            ibor_indices={f.index: source.ibor_indices[f.index] for f in active},
            fixing_days_by_leg={(f.trade_id, f.leg_no): source.fixing_days_by_leg[f.trade_id, f.leg_no]
                                for f in active},
            observed_fixings=source.observed_fixings))
        if (local.identity != ccs.identity or local.dates != ccs.dates
                or local.model_spec_fingerprint != ccs.model_spec_fingerprint
                or set(local.marks) & set(values)):
            raise UnsupportedInputError("source swap marks do not share one configured scenario identity")
        values.update(local.marks)
    if set(values) != set(book.trade_ids):
        raise UnsupportedInputError("source swap marks must price every trade exactly once")
    return ExposureLinearPortfolioMarks(values, book.maturities, ccs.dates,
                                         ccs.identity, ccs.model_spec_fingerprint)


def portfolio_raw_cube(raw_marks: ExposureLinearPortfolioMarks, book: ExposureSwapPortfolio) -> TradeMarkCube:
    ids = book.trade_ids
    values = np.stack([raw_marks[trade].T for trade in ids])
    return TradeMarkCube(ids, raw_marks.dates, values, raw_marks.identity.measure_currency,
                         raw_marks.identity.day_counter, raw_marks.identity.path_ids,
                         raw_marks.identity)
