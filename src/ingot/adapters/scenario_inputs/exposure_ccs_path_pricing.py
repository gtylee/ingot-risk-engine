"""Source-bound adapter for resolved CCS path valuation."""
from __future__ import annotations

from datetime import date
from math import isfinite
from typing import Mapping

from ingot.simulation.lgm import DiscountCurve
from ingot.products.ccs import CCSContractBook, ResetNotional
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.scenario_inputs.exposure_scenario_context import ExposureScenarioContext
from ingot.scenario_pricing.ccs import (CCSPathPricingBindings,
                                         price_ccs_path_economics)

from ingot.adapters.scenario_inputs.exposure_ccs_path_types import (
    ExposureCCSPathError, ExposureCCSPathValues, _path_arrays_fingerprint)
from ingot.adapters.scenario_inputs.exposure_ccs_path_source import (
    _fx_reset_adjustments, _projection_periods, _validate)


def _historical_fx_per_foreign(book: CCSContractBook,
                               observed: Mapping[tuple[str, date], float],
                               asof: date) -> dict[ResetNotional, float]:
    """Bind raw source fixing quotes to each reset's domestic-per-foreign amount."""
    result = {}
    for contract in book.contracts:
        resets = [coupon.reset_notional for coupon in contract.coupons
                  if coupon.payment_date > asof]
        resets.extend(event.reset_notional for event in contract.principal_events
                      if event.payment_date > asof)
        for reset in resets:
            if reset is None or reset.fixing_date > asof or reset in result:
                continue
            key = reset.source_fx_index, reset.fixing_date
            quote = float(observed[key])
            if not isfinite(quote) or quote <= 0:
                raise ExposureCCSPathError("historical source FX fixing must be positive")
            result[reset] = reset.amount(quote) / reset.foreign_amount
    return result


def price_exposure_ccs_paths(
    book: CCSContractBook,
    context: ExposureScenarioContext[ExposureMarketAssembly],
    discount_curves: Mapping[str, DiscountCurve],
    projection_curves: Mapping[str, DiscountCurve], *, initial_fx_spot: float,
) -> ExposureCCSPathValues:
    """Validate original Exposure bindings, then value resolved CCS path economics.

    The adapter owns raw source validation, calendar and quote orientation
    resolution, and provenance. Conditional Gaussian valuation runs in the
    simulation and scenario-pricing layers against these typed bindings.
    """
    if (not isinstance(context, ExposureScenarioContext)
            or not isinstance(context.market, ExposureMarketAssembly)):
        raise TypeError("CCS path valuation requires a resolved ExposureScenarioContext")
    paths, models, source_market = context.paths, context.models, context.market
    spec, observed_fixings, projection_fingerprints, fixing_source_sha256 = _validate(
        book, paths, models, discount_curves, projection_curves, initial_fx_spot,
        source_market)
    if (context.historical_fixings is not None
            and dict(context.historical_fixings) != observed_fixings):
        raise ExposureCCSPathError("scenario context fixings differ from the pinned CCS source")
    asof = paths.grid.calendar_dates[0]
    reset_adjustments = _fx_reset_adjustments(book, discount_curves, asof)
    bindings = CCSPathPricingBindings(
        book=book,
        paths=paths,
        models=models,
        discount_curves=discount_curves,
        projection_curves=projection_curves,
        gaussian_spec=spec,
        observed_fixings=observed_fixings,
        historical_fx_per_foreign=_historical_fx_per_foreign(
            book, observed_fixings, asof),
        reset_adjustments=reset_adjustments,
        projection_periods=_projection_periods(book, projection_curves, asof),
    )
    try:
        economics = price_ccs_path_economics(bindings)
    except ValueError as exc:
        raise ExposureCCSPathError(str(exc)) from exc
    return ExposureCCSPathValues(paths.grid.calendar_dates, paths.identity,
        economics.marks, economics.paid, economics.ledger,
        paths.model_spec_fingerprint, paths.model_fingerprints, paths.curve_fingerprints,
        projection_fingerprints, _path_arrays_fingerprint(paths), paths.domestic_deflator,
        tuple(sorted({**source_market.source_sha256,
                      "portfolio_ccs.xml": book.source_sha256,
                      "fx_conventions.xml": book.fx_convention_sha256,
                      "fixings_20160205.txt": fixing_source_sha256}.items())))
