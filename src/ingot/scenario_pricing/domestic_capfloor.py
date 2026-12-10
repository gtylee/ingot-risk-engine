"""Resolved cap/floor marks on a domestic-measure path set."""
from __future__ import annotations

from datetime import date
from math import isfinite, sqrt
from typing import Callable, Mapping

import QuantLib as ql
import numpy as np

from ingot.curve_views import curve_fingerprint
from ingot.products.capfloor import (CapFloorContract, bachelier_optionlet_unit_value,
                                     capfloor_forward_from_bonds)
from ingot.scenario_pricing.types import (
    MARKET_SURFACE_DIAGNOSTIC, MODEL_CONSISTENT_CONDITIONAL,
    ScenarioTradePathValues,
)
from ingot.simulation.domestic_paths import DomesticGaussianPaths
from ingot.simulation.lgm import DiscountCurve, LGM1F, LGMParams, parameter_fingerprint
from ingot.simulation.multicurrency import MultiCcyLgmParams, model_spec_fingerprint


def price_domestic_capfloor_paths(
    contract: CapFloorContract,
    paths: DomesticGaussianPaths,
    models: MultiCcyLgmParams,
    curves: Mapping[str, DiscountCurve],
    discount_curve: DiscountCurve,
    projection_curve: DiscountCurve,
    volatility_for_remaining: Callable[[date, date, float], float],
    historical_fixings: Mapping[date, float],
    *, volatility_type: str = "Normal", displacement: float = 0.0,
) -> ScenarioTradePathValues:
    """Reprice optionlets from an external volatility surface for diagnostics.

    This route deliberately accepts market volatility independent of the LGM
    path model. Its result is tagged ``market-surface-diagnostic`` and must not
    be treated as a model-consistent XVA conditional value. The callback
    supplies annualized remaining volatility on the index-rate strike; it may
    query term-stripped or direct optionlet nodes. Black and shifted-Black
    use the same remaining-time clock and source displacement.
    """
    if not callable(volatility_for_remaining):
        raise TypeError("diagnostic surface volatility query is required")
    _validate_surface_convention(volatility_type, displacement)
    return _price_domestic_capfloor_paths(
        contract, paths, models, curves, discount_curve, projection_curve,
        historical_fixings, volatility_for_remaining, model_consistent=False,
        volatility_type=volatility_type, displacement=displacement,
    )


def price_domestic_capfloor_model_paths(
    contract: CapFloorContract,
    paths: DomesticGaussianPaths,
    models: MultiCcyLgmParams,
    curves: Mapping[str, DiscountCurve],
    discount_curve: DiscountCurve,
    projection_curve: DiscountCurve,
    historical_fixings: Mapping[date, float],
) -> ScenarioTradePathValues:
    """Price caplets from the same LGM dynamics that generated the paths.

    Under the coupon-payment measure, the shifted index quantity
    ``1 + accrual * forward`` is lognormal in the one-factor LGM state. Its
    conditional log standard deviation is
    ``abs(H(end)-H(value))*sqrt(zeta(fixing)-zeta(observation))``. The Black
    value uses the model forward and conditional payment bond; no external
    optionlet volatility can be supplied. Other product shapes fail through
    the resolved contract and schedule checks shared with the diagnostic path.
    """
    return _price_domestic_capfloor_paths(
        contract, paths, models, curves, discount_curve, projection_curve,
        historical_fixings, None, model_consistent=True,
    )


def _price_domestic_capfloor_paths(
    contract: CapFloorContract,
    paths: DomesticGaussianPaths,
    models: MultiCcyLgmParams,
    curves: Mapping[str, DiscountCurve],
    discount_curve: DiscountCurve,
    projection_curve: DiscountCurve,
    historical_fixings: Mapping[date, float],
    volatility_for_remaining: Callable[[date, date, float], float] | None,
    *,
    model_consistent: bool,
    volatility_type: str = "Normal",
    displacement: float = 0.0,
) -> ScenarioTradePathValues:
    if not isinstance(contract, CapFloorContract) or not isinstance(paths, DomesticGaussianPaths):
        raise TypeError("resolved cap/floor contract and domestic paths are required")
    domestic, foreign = paths.domestic_currency, paths.foreign_currency
    currency = contract.currency.upper()
    currencies = {domestic, foreign}
    if (currency not in currencies or set(curves) != currencies
            or set(models.ir_params) != currencies
            or set(models.fx_vols) != {paths.fx_pair}
            or paths.model_spec_fingerprint != model_spec_fingerprint(models)):
        raise ValueError("cap/floor currency, curves, or model differs from domestic path pair")
    if model_consistent == callable(volatility_for_remaining):
        raise TypeError("model pricing takes no surface callback; diagnostic pricing requires one")
    if any(day > paths.grid.calendar_dates[0] or not isfinite(float(value))
           for day, value in historical_fixings.items()):
        raise ValueError("historical fixings must be finite and no later than path as-of")
    asof = paths.grid.calendar_dates[0]
    dates, times = paths.grid.calendar_dates, paths.grid.model_times
    if contract.end <= asof or contract.start >= contract.end:
        raise ValueError("cap/floor must contain future contractual periods")
    for ccy in currencies:
        position = 0 if ccy == domestic else 1
        if (parameter_fingerprint(models.ir_params[ccy]) != paths.model_fingerprints[position]
                or curve_fingerprint(curves[ccy], dates, times) != paths.curve_fingerprints[position]
                or curves[ccy].reference_date != asof or curves[ccy].day_counter != paths.grid.model_clock):
            raise ValueError("cap/floor model or source curve differs from supplied paths")
    for curve in (discount_curve, projection_curve):
        if (curve.reference_date != asof or curve.day_counter != paths.grid.model_clock
                or any(abs(curve.time_from_date(day)-time) > 1e-12
                       for day, time in zip(dates, times))):
            raise ValueError("cap/floor discount/projection clock differs from path grid")
    discount_position = 0 if currency == domestic else 1
    if curve_fingerprint(discount_curve, dates, times) != paths.curve_fingerprints[discount_position]:
        raise ValueError("cap/floor discount curve differs from the simulated currency curve")
    if any(abs(curve.time_from_date(day)-time) > 1e-12
           for day, time in zip(dates, times)):
        raise ValueError("cap/floor rate curve clock differs from path grid")

    old_date = ql.Settings.instance().evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    index = None
    try:
        ql.Settings.instance().evaluationDate = ql.Date.from_date(asof)
        ql.IborCoupon.createAtParCoupons()
        index = __import__("ingot.conventions.indices", fromlist=["make_index"]).make_index(
            contract.index_name, override=contract.index_override)
        if (index.currency().code().upper() != currency
                or index.tenor() != ql.Period(contract.tenor)
                or index.fixingCalendar().name() != contract.index_calendar.name()
                or index.fixingDays() != contract.fixing_days):
            raise ValueError("cap/floor index definition differs from resolved terms")
        schedule = ql.Schedule(ql.Date.from_date(contract.start), ql.Date.from_date(contract.end),
            ql.Period(contract.tenor), contract.calendar, contract.schedule_convention,
            contract.term_convention, contract.schedule_rule, contract.end_of_month)
        coupons = tuple(ql.as_floating_rate_coupon(cf) for cf in ql.IborLeg(
            [contract.notional], schedule, index, contract.day_count,
            contract.payment_convention, [contract.fixing_days], [contract.gearing],
            [contract.spread], withIndexedCoupons=False))
        active = tuple(coupon for coupon in coupons if coupon.date() > ql.Date.from_date(asof))
        if not active:
            raise ValueError("cap/floor has no future payable optionlets")
        grid_index = {day: i for i, day in enumerate(dates)}
        required = {asof}
        for coupon in active:
            fixing = date(coupon.fixingDate().year(), coupon.fixingDate().month(), coupon.fixingDate().dayOfMonth())
            payment = date(coupon.date().year(), coupon.date().month(), coupon.date().dayOfMonth())
            if fixing > asof:
                required.add(fixing)
            elif fixing not in historical_fixings:
                raise ValueError(f"missing raw historical {contract.index_name} fixing {fixing}")
            required.add(payment)
        if not required.issubset(set(dates)):
            raise ValueError("scenario grid must include every future fixing and payment date")

        model = LGM1F(models.ir_params[currency])
        rate_paths = paths.rate_domestic if currency == domestic else paths.rate_foreign
        values = np.zeros((len(dates), len(paths.identity.path_ids)))
        paid = np.zeros_like(values)
        specs = tuple((is_cap, float(strike), leg_sign)
            for is_cap, strike, leg_sign in (
                (True, contract.cap_strike, 1),
                (False, contract.floor_strike, -1 if contract.cap_strike is not None else 1))
            if strike is not None)
        for coupon in active:
            fixing = date(coupon.fixingDate().year(), coupon.fixingDate().month(), coupon.fixingDate().dayOfMonth())
            payment = date(coupon.date().year(), coupon.date().month(), coupon.date().dayOfMonth())
            value_date = date(index.valueDate(coupon.fixingDate()).year(), index.valueDate(coupon.fixingDate()).month(), index.valueDate(coupon.fixingDate()).dayOfMonth())
            forecast_end_q = index.valueDate(index.fixingDate(coupon.accrualEndDate()))
            forecast_end = date(forecast_end_q.year(), forecast_end_q.month(), forecast_end_q.dayOfMonth())
            accrual = float(coupon.accrualPeriod())
            index_accrual = float(index.dayCounter().yearFraction(
                ql.Date.from_date(value_date), ql.Date.from_date(forecast_end)))
            if forecast_end <= value_date or accrual <= 0 or index_accrual <= 0:
                raise ValueError("at-par index forecast dates or coupon accrual are invalid")
            if fixing <= asof:
                locked = np.full(len(paths.identity.path_ids), float(historical_fixings[fixing]))
                basis = 1.0
            else:
                basis = ((projection_curve.discount_date(value_date)/projection_curve.discount_date(forecast_end))
                         / (discount_curve.discount_date(value_date)/discount_curve.discount_date(forecast_end)))
                fi = grid_index[fixing]
                ftime = times[fi]
                p_v = model.conditional_bond(ftime, discount_curve.time_from_date(value_date), rate_paths[fi], discount_curve)
                p_e = model.conditional_bond(ftime, discount_curve.time_from_date(forecast_end), rate_paths[fi], discount_curve)
                locked = capfloor_forward_from_bonds(basis, p_v, p_e, 1.0, index_accrual)
            for row, (day, time) in enumerate(zip(dates, times)):
                if day > payment:
                    continue
                pay_time = discount_curve.time_from_date(payment)
                if day >= fixing:
                    forward = locked
                    pay_bond = (None if day == payment else model.conditional_bond(
                        time, pay_time, rate_paths[row], discount_curve))
                    for is_cap, strike, leg_sign in specs:
                        coupon_rate = contract.gearing * forward + contract.spread
                        payoff = (np.maximum(coupon_rate-strike, 0.0) if is_cap else
                                  np.maximum(strike-coupon_rate, 0.0))
                        amount = contract.position*leg_sign*contract.notional*accrual*payoff
                        if day == payment:
                            paid[row] += amount
                        else:
                            values[row] += amount*pay_bond
                    continue
                vtime, etime = discount_curve.time_from_date(value_date), discount_curve.time_from_date(forecast_end)
                ftime = discount_curve.time_from_date(fixing)
                if not (time <= ftime <= vtime < etime and pay_time >= ftime):
                    raise ValueError("cap/floor fixing, value, accrual end and payment ordering is invalid")
                p_v = model.conditional_bond(time, vtime, rate_paths[row], discount_curve)
                p_e = model.conditional_bond(time, etime, rate_paths[row], discount_curve)
                variance = model.zeta(ftime)-model.zeta(time)
                adjustment = np.exp((model.H(etime)-model.H(vtime))
                    *(model.H(etime)-model.H(pay_time))*variance)
                forward = capfloor_forward_from_bonds(basis, p_v, p_e, adjustment, index_accrual)
                pay_bond = model.conditional_bond(time, pay_time, rate_paths[row], discount_curve)
                for is_cap, strike, leg_sign in specs:
                    # The optionlet surface is quoted on the underlying index
                    # rate. Convert the coupon strike back through the signed
                    # gearing and spread before querying its strike dimension.
                    index_strike = (strike-contract.spread)/contract.gearing
                    if model_consistent:
                        shifted_forward = 1.0 + index_accrual * forward
                        shifted_strike = 1.0 + index_accrual * index_strike
                        if (not np.isfinite(shifted_forward).all()
                                or np.any(shifted_forward <= 0)
                                or not isfinite(shifted_strike)):
                            raise ValueError("LGM shifted-forward option inputs must be finite and positive")
                        call_on_shifted = ((is_cap and contract.gearing > 0)
                                           or (not is_cap and contract.gearing < 0))
                        option_type = ql.Option.Call if call_on_shifted else ql.Option.Put
                        log_stddev = abs(model.H(etime)-model.H(vtime)) * sqrt(max(variance, 0.0))
                        if shifted_strike <= 0:
                            shifted_value = (shifted_forward-shifted_strike
                                             if call_on_shifted else np.zeros_like(pay_bond))
                        else:
                            shifted_value = np.fromiter((
                                ql.blackFormula(option_type, shifted_strike, float(fwd),
                                                log_stddev, 1.0)
                                for fwd in shifted_forward
                            ), dtype=float, count=len(paths.identity.path_ids))
                        unit = abs(contract.gearing)/index_accrual * shifted_value
                    else:
                        volatility = float(volatility_for_remaining(day, fixing, index_strike))
                        if not isfinite(volatility) or volatility < 0:
                            raise ValueError("optionlet volatility must be finite and nonnegative")
                        stddev = volatility * sqrt(max(ftime-time, 0.0))
                        if volatility_type == "Normal":
                            unit = bachelier_optionlet_unit_value(
                                contract.gearing * forward + contract.spread,
                                strike, abs(contract.gearing) * stddev, is_cap)
                        else:
                            shifted_forward = forward + displacement
                            shifted_strike = index_strike + displacement
                            if (not np.isfinite(shifted_forward).all()
                                    or np.any(shifted_forward <= 0)
                                    or not isfinite(shifted_strike) or shifted_strike <= 0):
                                raise ValueError("Black optionlet forward and strike must be positive after displacement")
                            call_on_index = ((is_cap and contract.gearing > 0)
                                             or (not is_cap and contract.gearing < 0))
                            option_type = ql.Option.Call if call_on_index else ql.Option.Put
                            unit = abs(contract.gearing) * np.fromiter((
                                ql.blackFormula(option_type, index_strike, float(fwd), stddev,
                                                1.0, displacement)
                                for fwd in forward
                            ), dtype=float, count=len(paths.identity.path_ids))
                    values[row] += contract.position*leg_sign*contract.notional*accrual*pay_bond*unit
        return ScenarioTradePathValues(dates, values, paid, contract.trade_id,
            currency, paths.identity,
            MODEL_CONSISTENT_CONDITIONAL if model_consistent else MARKET_SURFACE_DIAGNOSTIC,
            model_spec_fingerprint(models))
    finally:
        ql.Settings.instance().evaluationDate = old_date
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()


def _validate_surface_convention(volatility_type: str, displacement: float) -> None:
    if (volatility_type not in {"Normal", "Lognormal", "ShiftedLognormal"}
            or not isfinite(displacement) or displacement < 0
            or (volatility_type != "ShiftedLognormal" and displacement != 0)):
        raise ValueError("invalid cap/floor volatility type or displacement")
