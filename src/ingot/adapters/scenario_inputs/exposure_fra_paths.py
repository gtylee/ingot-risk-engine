"""Bounded Exposure FRA portfolio marks on supplied domestic EUR scenario paths."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.curve_views import ContinuousCurveView, curve_fingerprint
from ingot.cashflows.path_valuation import add_dated_cashflow_paths
from ingot.adapters.ore_exposure_simulation_market import (
    build_exposure_fra_path_curves, build_exposure_fra_simulation_market)
from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import ExposureFraPricingDiagnostic
from ingot.adapters.scenario_inputs.exposure_scenario_context import ExposureScenarioContext
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT, DomesticGaussianPaths
from ingot.simulation.lgm import LGMParams, parameter_fingerprint
from ingot.simulation.multicurrency import MultiCcyLgmParams, model_spec_fingerprint


@dataclass(frozen=True)
class ExposureFraPathValues:
    """EUR ex-dividend marks and settled ledger in [date,path] order."""
    dates: tuple[date, ...]
    identity: ScenarioIdentity
    marks_eur: Mapping[str, np.ndarray]
    paid_eur: Mapping[str, np.ndarray]
    locked_coupon_events: tuple[tuple[str, int, date, date], ...]
    source_valuation_digest: str
    simulation_xml_sha256: str
    model_spec_fingerprint: str
    model_fingerprints: tuple[str, str]
    curve_fingerprints: tuple[str, str]
    grid_model_times: tuple[float, ...]
    scope: str = "source_resampled_t0_supplied_paths_zero_rate_volatility"

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.identity.path_ids))
        if not self.dates or self.dates[0] != self.identity.clock_reference_date:
            raise ValueError("FRA path dates must start at the scenario reference date")
        if (any(not isinstance(value, str) or not value for value in (
                self.source_valuation_digest, self.simulation_xml_sha256,
                self.model_spec_fingerprint, *self.model_fingerprints, *self.curve_fingerprints))
                or len(self.model_fingerprints) != 2 or len(self.curve_fingerprints) != 2
                or len(self.grid_model_times) != len(self.dates)):
            raise ValueError("FRA path provenance and model grid are required")
        for name in ("marks_eur", "paid_eur"):
            values = {}
            for key, value in getattr(self, name).items():
                array = np.array(value, dtype=float, copy=True)
                if array.shape != shape or not np.isfinite(array).all():
                    raise ValueError(f"{name}[{key}] must be finite [date,path] values")
                array.setflags(write=False)
                values[key] = array
            object.__setattr__(self, name, MappingProxyType(values))

    def assert_compatible(self, source: ExposureFraPricingDiagnostic,
                          paths: DomesticGaussianPaths) -> None:
        if (source.curve_kind != "source_resampled_simulation_t0"
                or source.simulation_market is None
                or source.valuation_digest != self.source_valuation_digest
                or source.simulation_market.source_sha256 != self.simulation_xml_sha256):
            raise ValueError("FRA path result requires matching source valuation and simulation XML")
        if (paths.identity != self.identity or paths.grid.calendar_dates != self.dates
                or paths.grid.model_times != self.grid_model_times
                or paths.model_spec_fingerprint != self.model_spec_fingerprint
                or paths.model_fingerprints != self.model_fingerprints
                or paths.curve_fingerprints != self.curve_fingerprints):
            raise ValueError("gain requires matching scenario identity, model, curves, and grid")

    def deflated_gain(self, trade_id: str, source: ExposureFraPricingDiagnostic,
                      paths: DomesticGaussianPaths) -> np.ndarray:
        self.assert_compatible(source, paths)
        deflator = paths.domestic_deflator
        return self.marks_eur[trade_id] * deflator + np.cumsum(
            self.paid_eur[trade_id] * deflator, axis=0)


def _require_canonical_sampled_pricing(source: ExposureFraPricingDiagnostic) -> None:
    """Check the exact source resampling before any supplied-path valuation."""
    sampled = source.simulation_market
    if sampled is None:
        raise ValueError("source-resampled FRA pricing market required")
    canonical = build_exposure_fra_simulation_market(source.market)
    if (sampled.source_sha256 != canonical.source_sha256
            or sampled.asof != canonical.asof or sampled.tenors != canonical.tenors
            or dict(sampled.source_curve_fingerprints) != dict(canonical.source_curve_fingerprints)
            or dict(sampled.selected_role.fx_spots) != dict(canonical.selected_role.fx_spots)):
        raise ValueError("sampled FRA pricing role differs from canonical source resampling")
    for role in ("discount_curves", "index_curves"):
        supplied = getattr(sampled.selected_role, role)
        expected = getattr(canonical.selected_role, role)
        if set(supplied) != set(expected):
            raise ValueError("sampled FRA pricing role differs from canonical source resampling")
        for name, curve in supplied.items():
            reference = expected[name]
            if (type(curve) is not type(reference)
                    or curve.referenceDate() != reference.referenceDate()
                    or curve.dayCounter().name() != reference.dayCounter().name()
                    or tuple(curve.dates()) != tuple(reference.dates())
                    or any(abs(curve.discount(day) - reference.discount(day)) > 1e-12
                           for day in reference.dates())):
                raise ValueError("sampled FRA pricing role differs from canonical source resampling")
    source.valuation_digest  # enforces the no-jump log-linear pricing recipe


def price_exposure_fra_supplied_paths(
    context: ExposureScenarioContext[ExposureFraPricingDiagnostic],
    curves: Mapping[str, ContinuousCurveView],
) -> ExposureFraPathValues:
    """Value original dated flows with source t0 rates and pathwise EUR/USD FX.

    Rate volatility is deliberately zero: FRA and averaged-overnight projected
    rates are deterministic until their fixing/accrual events, then locked.
    Stochastic rate coupon projection and native cross-asset calibration are
    outside this bounded supplied-path diagnostic.
    """
    if (not isinstance(context, ExposureScenarioContext)
            or not isinstance(context.market, ExposureFraPricingDiagnostic)):
        raise TypeError("FRA supplied paths require the resolved ExposureScenarioContext")
    source, paths, models = context.market, context.paths, context.models
    if context.historical_fixings is not None:
        raise ValueError("FRA supplied paths use fixing values already bound to the source valuation")
    if source.curve_kind != "source_resampled_simulation_t0":
        raise ValueError("path cashflows require source-resampled simulation t0 pricing")
    _require_canonical_sampled_pricing(source)
    if (paths.identity.measure != DOMESTIC_BANK_ACCOUNT
            or paths.domestic_currency != "EUR" or paths.foreign_currency != "USD"
            or set(curves) != {"EUR", "USD"}
            or set(models.ir_params) != {"EUR", "USD"}
            or set(models.fx_vols) != {"USD/EUR"}):
        raise ValueError("FRA diagnostic requires EUR domestic and USD foreign supplied paths")
    if paths.grid.calendar_dates[0] != source.market.asof or paths.grid.model_clock != "ACT/365F":
        raise ValueError("FRA path clock differs from source market")
    if paths.model_spec_fingerprint != model_spec_fingerprint(models):
        raise ValueError("supplied paths differ from explicit model specification")
    source_curves = build_exposure_fra_path_curves(source.market)
    for position, currency in enumerate(("EUR", "USD")):
        param: LGMParams = models.ir_params[currency]
        if any(alpha != 0 for alpha in param.alpha_values):
            raise ValueError("stochastic rates require a separately validated fixing model")
        if (paths.model_fingerprints[position] != parameter_fingerprint(param)
                or paths.curve_fingerprints[position] != curve_fingerprint(
                    curves[currency], paths.grid.calendar_dates, paths.grid.model_times)):
            raise ValueError("supplied path model or source-resampled curve differs")
        if curve_fingerprint(curves[currency], paths.grid.calendar_dates, paths.grid.model_times) != curve_fingerprint(
                source_curves[currency], paths.grid.calendar_dates, paths.grid.model_times):
            raise ValueError("supplied curve is not the pinned source-resampled simulation curve")
        if (curves[currency].reference_date != source.market.asof
                or curves[currency].day_counter != "ACT/365F"
                or any(abs(curves[currency].time_from_date(d) - t) > 1e-12
                       for d, t in zip(paths.grid.calendar_dates, paths.grid.model_times))):
            raise ValueError("supplied curve clock differs from source simulation market")
    if (np.max(np.abs(paths.rate_domestic)) > 1e-12
            or np.max(np.abs(paths.rate_foreign)) > 1e-12):
        raise ValueError("zero-rate-volatility paths must have zero rate states")
    source_spot = source.market.roles["pricing"].local_to_eur("USD")
    if not np.allclose(paths.fx_spot[0], source_spot, rtol=0, atol=1e-12):
        raise ValueError("supplied USD/EUR spot differs from source FX quote")
    dates = paths.grid.calendar_dates
    date_index = {day: i for i, day in enumerate(dates)}
    required = {source.market.asof}
    for row in source.cashflows:
        required.add(row.payment_date)
        if row.projected_rate is not None:
            required.add(row.fixing_date if row.product_type == "ForwardRateAgreement" else row.accrual_end)
    if not required.issubset(date_index):
        raise ValueError("path grid omits a source fixing, accrual, or payment event")
    ndate, npath = paths.fx_spot.shape
    marks = {key: np.zeros((ndate, npath)) for key in source.npv_base}
    paid = {key: np.zeros((ndate, npath)) for key in source.npv_base}
    discounts = {currency: np.asarray([
        curves[currency].discount(time) for time in paths.grid.model_times], dtype=float)
        for currency in {row.currency for row in source.cashflows}}
    fx_paths = {"EUR": np.ones_like(paths.fx_spot), "USD": paths.fx_spot}
    locked: list[tuple[str, int, date, date]] = []
    for row in source.cashflows:
        lock_date = (row.fixing_date if row.product_type == "ForwardRateAgreement" else row.accrual_end) if row.projected_rate is not None else None
        if lock_date is not None:
            if lock_date > row.payment_date:
                raise ValueError("coupon fixing or accrual occurs after payment")
            locked.append((row.trade_id, row.leg_number, row.payment_date, lock_date))
        pay_idx = date_index[row.payment_date]
        add_dated_cashflow_paths(marks[row.trade_id], paid[row.trade_id],
            payment_row=pay_idx, amount_local=row.amount_local,
            discount_factors=discounts[row.currency],
            fx_local_to_base=fx_paths[row.currency])
    for key in marks:
        if not np.allclose(marks[key][0], source.npv_base[key], rtol=0, atol=1e-7):
            raise ValueError("source-resampled t0 mark differs from deterministic ledger")
    return ExposureFraPathValues(dates, paths.identity, marks, paid, tuple(locked),
                                 source.valuation_digest, source.simulation_market.source_sha256,
                                 paths.model_spec_fingerprint, paths.model_fingerprints,
                                 paths.curve_fingerprints, paths.grid.model_times)
