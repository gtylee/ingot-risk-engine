"""Raw-source validation and resolved schedule bindings for Exposure CCS paths."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Mapping

import numpy as np
import QuantLib as ql

from ingot.curve_views import curve_fingerprint
from ingot.adapters.ore_exposure_market_types import (
    ExposureMarketAssembly, ExposureMarketAssemblyError,
)
from ingot.adapters.ore_exposure_market import _PINNED_FIXINGS_SHA256
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT, DomesticGaussianPaths
from ingot.simulation.domestic_transition import DomesticGaussianSpec
from ingot.simulation.lgm import DiscountCurve, parameter_fingerprint
from ingot.simulation.multicurrency import MultiCcyLgmParams, model_spec_fingerprint
from ingot.products.ccs import CCSContractBook
from ingot.adapters.product_inputs.ore_ccs import _CONVENTIONS_SHA256, _PORTFOLIO_SHA256

from ingot.adapters.scenario_inputs.exposure_ccs_path_types import ExposureCCSPathError
from ingot.scenario_pricing.ccs import CCSProjectionPeriod

def _qd(day: date) -> ql.Date:
    return ql.Date.from_date(day)

def _py(day: ql.Date) -> date:
    return date(day.year(), day.month(), day.dayOfMonth())

def _index(name: str):
    constructors = {"EUR-EURIBOR-3M": ql.Euribor3M,
                    "EUR-EURIBOR-6M": ql.Euribor6M,
                    "USD-LIBOR-6M": lambda: ql.USDLibor(ql.Period("6M"))}
    try:
        return constructors[name]()
    except KeyError as exc:
        raise ExposureCCSPathError(f"unsupported floating index {name}") from exc

def _projection_periods(book: CCSContractBook, projections: Mapping[str, DiscountCurve],
                        asof: date
                        ) -> dict[tuple[str, int, int], CCSProjectionPeriod]:
    """Resolve source index calendars and accruals before scenario valuation."""
    result = {}
    for contract in book.contracts:
        for coupon in contract.coupons:
            if (coupon.payment_date <= asof or coupon.index is None
                    or coupon.fixing_date is None or coupon.fixing_date <= asof):
                continue
            index = _index(coupon.index)
            fixing = _qd(coupon.fixing_date)
            value_date = index.valueDate(fixing)
            next_fixing = index.fixingCalendar().advance(
                _qd(coupon.accrual_end), -2, ql.Days)
            projection_end = index.fixingCalendar().advance(
                next_fixing, index.fixingDays(), ql.Days)
            value = _py(value_date)
            maturity = _py(projection_end)
            curve = projections[coupon.index]
            period = CCSProjectionPeriod(value, maturity,
                curve.time_from_date(value), curve.time_from_date(maturity),
                float(index.dayCounter().yearFraction(value_date, projection_end)))
            key = (coupon.trade_id, coupon.leg_no, coupon.number)
            if key in result:
                raise ExposureCCSPathError(f"duplicate CCS coupon projection key {key}")
            result[key] = period
    return result

def _source_fixings(source_market: ExposureMarketAssembly
                    ) -> tuple[dict[tuple[str, date], float], str, Path]:
    input_dir = (source_market.entrypoint.parent / "../../Input").resolve()
    path = input_dir / "fixings_20160205.txt"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExposureCCSPathError("pinned Exposure fixing file is unavailable") from exc
    digest = sha256(raw).hexdigest()
    if (digest != _PINNED_FIXINGS_SHA256
            or source_market.source_sha256.get("fixingDataFile") != digest):
        raise ExposureCCSPathError("Exposure historical fixings differ from pinned raw source")
    result = {}
    for line in raw.decode("utf-8").splitlines():
        fields = line.split()
        if len(fields) != 3 or fields[1] not in {
                "EUR-EURIBOR-3M", "EUR-EURIBOR-6M", "USD-LIBOR-6M",
                "FX-ECB-EUR-USD"}:
            continue
        try:
            key = (fields[1], date.fromisoformat(fields[0]))
            value = float(fields[2])
        except ValueError as exc:
            raise ExposureCCSPathError("malformed pinned historical fixing") from exc
        if key in result or key[1] > source_market.asof or not isfinite(value):
            raise ExposureCCSPathError(f"duplicate, future or invalid raw fixing {key}")
        result[key] = value
    return result, digest, path

def _build_spec(models: MultiCcyLgmParams,
                curves: Mapping[str, DiscountCurve]) -> DomesticGaussianSpec:
    domestic, foreign, pair = "EUR", "USD", "USD/EUR"
    labels = tuple([f"IR:{c}" for c in sorted(models.ir_params)]
                   + [f"FX:{p}" for p in sorted(models.fx_vols)])
    order = (labels.index("IR:EUR"), labels.index("IR:USD"), labels.index("FX:USD/EUR"))
    corr = tuple(tuple(models.correlation[i][j] for j in order) for i in order)
    knots, vols = models.fx_vols[pair]
    return DomesticGaussianSpec(models.ir_params[domestic], models.ir_params[foreign],
                                curves[domestic], curves[foreign], knots, vols, corr)

def _validate(book: CCSContractBook, paths: DomesticGaussianPaths,
              models: MultiCcyLgmParams, curves: Mapping[str, DiscountCurve],
              projections: Mapping[str, DiscountCurve], initial_fx_spot: float,
              source_market: ExposureMarketAssembly
              ) -> tuple[DomesticGaussianSpec, dict[tuple[str, date], float],
                         tuple[tuple[str, str], ...], str]:
    if (set(models.ir_params) != {"EUR", "USD"} or set(models.fx_vols) != {"USD/EUR"}
            or paths.identity.measure != DOMESTIC_BANK_ACCOUNT
            or paths.domestic_currency != "EUR" or paths.foreign_currency != "USD"
            or paths.fx_pair != "USD/EUR" or set(curves) != {"EUR", "USD"}
            or set(projections) != {"EUR-EURIBOR-3M", "EUR-EURIBOR-6M", "USD-LIBOR-6M"}):
        raise ExposureCCSPathError("original EUR/USD CCS and domestic EUR/USD paths are required")
    expected = {"CCSwap": (105, 4), "XCCY_Swap_EUR_USD": (40, 4),
                "XCCY_Swap_EUR_USD_RESET": (40, 42)}
    if (len(book.contracts) != 3
            or len({c.trade_id for c in book.contracts}) != 3
            or {c.trade_id: (len(c.coupons), len(c.principal_events)) for c in book.contracts} != expected):
        raise ExposureCCSPathError("the pinned three-trade Exposure CCS contract book is required")
    if (book.source_sha256 != _PORTFOLIO_SHA256
            or book.fx_convention_sha256 != _CONVENTIONS_SHA256):
        raise ExposureCCSPathError("the pinned ORE Exposure CCS source hashes are required")
    if (source_market.entrypoint.stem != "ore_ccs"
            or source_market.asof != paths.grid.calendar_dates[0]
            or source_market.source_sha256.get("portfolioFile") != book.source_sha256
            or source_market.source_sha256.get("conventionsFile") != book.fx_convention_sha256):
        raise ExposureCCSPathError("pinned raw Exposure CCS market inputs are required")
    try:
        source_market.assert_sources_unchanged()
    except ExposureMarketAssemblyError as exc:
        raise ExposureCCSPathError("Exposure CCS source market is stale") from exc
    pricing = source_market.roles["pricing"]
    usd6m = source_market.usd6m_projection_closure
    selector = pricing.selector.objects["IndexForwardingCurves"].values.get("USD-LIBOR-6M")
    if (pricing.missing or selector != "Yield/USD/USD6M" or usd6m is None
            or source_market.available_curves.get(selector) is not usd6m.usd6m
            or pricing.index_curves.get("USD-LIBOR-6M") is not usd6m.usd6m
            or usd6m.usd1d is not source_market.available_curves.get("Yield/USD/USD1D")
            or usd6m.usd3m is not source_market.available_curves.get("Yield/USD/USD3M")
            or source_market.curve_quote_key_sha256.get("USD6M") != usd6m.quote_key_sha256):
        raise ExposureCCSPathError("Exposure CCS selected USD6M projection dependencies differ")
    observed_fixings, fixing_source_sha256, _ = _source_fixings(source_market)
    if (paths.model_spec_fingerprint != model_spec_fingerprint(models)
            or paths.model_fingerprints != tuple(parameter_fingerprint(models.ir_params[c])
                                                   for c in ("EUR", "USD"))):
        raise ExposureCCSPathError("supplied paths differ from the explicit two-LGM/FX model")
    dates, times = paths.grid.calendar_dates, paths.grid.model_times
    if (paths.grid.model_clock != "ACT/365F" or dates[0] != curves["EUR"].reference_date
            or dates[0] != curves["USD"].reference_date
            or paths.identity.measure_currency != "EUR"):
        raise ExposureCCSPathError("scenario clock or domestic measure differs from source")
    for i, currency in enumerate(("EUR", "USD")):
        curve = curves[currency]
        if (curve.reference_date != dates[0] or curve.day_counter != "ACT/365F"
                or paths.curve_fingerprints[i] != curve_fingerprint(curve, dates, times)):
            raise ExposureCCSPathError(f"{currency} source discount curve differs from paths")
        param = models.ir_params[currency]
        if param.model_reference_date not in {None, dates[0]}:
            raise ExposureCCSPathError(f"{currency} LGM reference date differs from paths")
    for key, curve in projections.items():
        if curve.reference_date != dates[0] or curve.day_counter != "ACT/365F":
            raise ExposureCCSPathError(f"{key} projection curve clock differs from paths")
    if (not isfinite(initial_fx_spot) or initial_fx_spot <= 0
            or not np.allclose(paths.fx_spot[0], initial_fx_spot, rtol=0, atol=1e-12)
            or not np.isclose(initial_fx_spot,
                              source_market.roles["pricing"].local_to_eur("USD"),
                              rtol=0, atol=1e-12)):
        raise ExposureCCSPathError("path FX must be EUR per USD and match the declared source spot")
    source_discounts = pricing.discount_curves
    projection_source = dict(pricing.index_curves)
    fx_calendar = ql.JointCalendar(ql.TARGET(),
        ql.UnitedStates(ql.UnitedStates.Settlement), ql.UnitedKingdom())
    projection_dates = set(dates)
    projection_dates.add(_py(fx_calendar.advance(fx_calendar.adjust(_qd(dates[0])),
                                                 2, ql.Days)))
    for contract in book.contracts:
        for coupon in contract.coupons:
            if (coupon.payment_date <= dates[0] or coupon.index is None
                    or coupon.fixing_date is None or coupon.fixing_date <= dates[0]):
                continue
            index = _index(coupon.index)
            fixing = _qd(coupon.fixing_date)
            value_date = index.valueDate(fixing)
            end_date = index.fixingCalendar().advance(
                index.fixingCalendar().advance(_qd(coupon.accrual_end), -2, ql.Days),
                index.fixingDays(), ql.Days)
            projection_dates.update((_py(value_date), _py(end_date)))
        for event in contract.principal_events:
            if (event.payment_date > dates[0] and event.reset_notional is not None
                    and event.reset_notional.fixing_date > dates[0]):
                fixing = _qd(event.reset_notional.fixing_date)
                projection_dates.add(_py(fx_calendar.advance(fixing, 2, ql.Days)))
    projection_dates_tuple = tuple(sorted(projection_dates))
    for currency in ("EUR", "USD"):
        source_curve = source_discounts[currency]
        for day in projection_dates_tuple:
            time = curves[currency].time_from_date(day)
            expected_df = float(source_curve.discount(_qd(day)))
            actual_df = float(curves[currency].discount(time))
            if not np.isclose(actual_df, expected_df, rtol=1e-10, atol=1e-12):
                raise ExposureCCSPathError(
                    f"{currency} path discount curve differs from pinned raw market at {day}")
    projection_fingerprints = []
    for key, curve in sorted(projections.items()):
        source_curve = projection_source[key]
        if (curve.reference_date != dates[0] or curve.day_counter != "ACT/365F"
                or source_curve.referenceDate() != _qd(dates[0])):
            raise ExposureCCSPathError(f"{key} projection curve clock differs from pinned source")
        for day in projection_dates_tuple:
            time = curve.time_from_date(day)
            expected_df = float(source_curve.discount(_qd(day)))
            actual_df = float(curve.discount(time))
            if not np.isclose(actual_df, expected_df, rtol=1e-10, atol=1e-12):
                raise ExposureCCSPathError(
                    f"{key} projection differs from pinned raw market at {day}")
        fingerprint = curve_fingerprint(
            curve, projection_dates_tuple,
            tuple(curve.time_from_date(day) for day in projection_dates_tuple))
        projection_fingerprints.append((key, fingerprint))
    date_index = {day: i for i, day in enumerate(dates)}
    needed = {dates[0]}
    for contract in book.contracts:
        for coupon in contract.coupons:
            if coupon.payment_date <= dates[0]:
                continue
            needed.update(day for day in (coupon.accrual_start, coupon.accrual_end,
                                          coupon.payment_date) if day > dates[0])
            if coupon.fixing_date is not None and coupon.fixing_date > dates[0]:
                needed.add(coupon.fixing_date)
            if coupon.reset_notional is not None and coupon.reset_notional.fixing_date > dates[0]:
                needed.add(coupon.reset_notional.fixing_date)
            elif coupon.reset_notional is not None:
                key = (coupon.reset_notional.source_fx_index, coupon.reset_notional.fixing_date)
                if key not in observed_fixings:
                    raise ExposureCCSPathError(f"missing historical FX reset fixing {key}")
        for event in contract.principal_events:
            if event.payment_date <= dates[0]:
                continue
            needed.add(event.payment_date)
            if event.reset_notional is not None and event.reset_notional.fixing_date > dates[0]:
                needed.add(event.reset_notional.fixing_date)
            elif event.reset_notional is not None:
                key = (event.reset_notional.source_fx_index, event.reset_notional.fixing_date)
                if key not in observed_fixings:
                    raise ExposureCCSPathError(f"missing historical FX reset fixing {key}")
    if not needed.issubset(date_index):
        missing = sorted(needed - date_index.keys())
        raise ExposureCCSPathError(f"scenario grid omits required CCS event dates: {missing[:4]}")
    for contract in book.contracts:
        for coupon in contract.coupons:
            if (coupon.payment_date > dates[0] and coupon.index is not None
                    and coupon.fixing_date is not None and coupon.fixing_date <= dates[0]
                    and (coupon.index, coupon.fixing_date) not in observed_fixings):
                raise ExposureCCSPathError(
                    f"missing historical index fixing {(coupon.index, coupon.fixing_date)}")
    return (_build_spec(models, curves), observed_fixings,
            tuple(projection_fingerprints), fixing_source_sha256)


def _fx_reset_adjustments(book: CCSContractBook,
                          curves: Mapping[str, DiscountCurve],
                          asof: date) -> dict[date, float]:
    """Resolve the pinned source's fixing-date/value-date FX correction."""
    calendar = ql.JointCalendar(ql.TARGET(),
        ql.UnitedStates(ql.UnitedStates.Settlement), ql.UnitedKingdom())
    reference = _qd(asof)
    spot_value = calendar.advance(calendar.adjust(reference), 2, ql.Days)

    def ratio(day: ql.Date) -> float:
        value_date = _py(day)
        domestic = curves["EUR"].discount(curves["EUR"].time_from_date(value_date))
        foreign = curves["USD"].discount(curves["USD"].time_from_date(value_date))
        return foreign / domestic

    spot_ratio = ratio(spot_value)
    reset_dates = {coupon.reset_notional.fixing_date
                   for contract in book.contracts for coupon in contract.coupons
                   if coupon.reset_notional is not None}
    reset_dates.update(event.reset_notional.fixing_date
                       for contract in book.contracts for event in contract.principal_events
                       if event.reset_notional is not None)
    result = {}
    for fixing_day in reset_dates:
        fixing = _qd(fixing_day)
        value_day = calendar.advance(fixing, 2, ql.Days)
        result[fixing_day] = ratio(value_day) / (spot_ratio * ratio(fixing))
        if not isfinite(result[fixing_day]) or result[fixing_day] <= 0:
            raise ExposureCCSPathError("invalid source FX reset settlement adjustment")
    return result
