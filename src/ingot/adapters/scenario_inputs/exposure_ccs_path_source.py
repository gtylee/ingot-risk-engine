"""Bounded stochastic path valuation for the original EUR/USD CCS contracts.

The implementation uses exact Gaussian exponential moments under the supplied
EUR domestic account measure. FX reset amounts and at-par index coupons stay
path dependent through their fixing dates. Projection curves and fixing data
are bound to the pinned raw Exposure inputs. Native scenario-date FX settlement
parity remains gated because supplied paths carry no scenario yield curves.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import exp, isfinite
from types import MappingProxyType
from pathlib import Path
from typing import Mapping

import numpy as np
import QuantLib as ql

from ingot.curve_views import curve_fingerprint
from ingot.adapters.ore_exposure_market import (ExposureMarketAssembly,
    _PINNED_FIXINGS_SHA256)
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources
from ingot.adapters.market_inputs.exposure_usd6m import build_exposure_usd6m_closure
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT, DomesticGaussianPaths
from ingot.simulation.domestic_transition import (DomesticGaussianSpec,
    domestic_transition, innovation_cross_covariance)
from ingot.simulation.lgm import DiscountCurve, LGM1F, parameter_fingerprint
from ingot.simulation.multicurrency import MultiCcyLgmParams, model_spec_fingerprint
from ingot.products.ccs import CCSCoupon, CCSContractBook, CCSPrincipalEvent
from ingot.adapters.product_inputs.ore_ccs import _CONVENTIONS_SHA256, _PORTFOLIO_SHA256

from ingot.adapters.scenario_inputs.exposure_ccs_path_types import ExposureCCSPathError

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
              ) -> tuple[dict[date, int], DomesticGaussianSpec,
                         dict[tuple[str, date], float], tuple[tuple[str, str], ...], str]:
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
    expected_missing = ("pricing:IndexForwardingCurves:USD-LIBOR-6M:Yield/USD/USD6M",)
    if source_market.roles["pricing"].missing != expected_missing:
        raise ExposureCCSPathError("Exposure CCS selected pricing dependencies differ")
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
    source_discounts = source_market.roles["pricing"].discount_curves
    projection_source = dict(source_market.roles["pricing"].index_curves)
    input_dir = (source_market.entrypoint.parent / "../../Input").resolve()
    usd6 = build_exposure_usd6m_closure(ExposureUsdSources(
        input_dir / "curveconfig.xml", input_dir / "conventions.xml",
        input_dir / "market_20160205.txt", source_market.asof))
    projection_source["USD-LIBOR-6M"] = usd6.usd6m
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
    return (date_index, _build_spec(models, curves), observed_fixings,
            tuple(projection_fingerprints), fixing_source_sha256)
