"""Calibrate caller-owned cap/floor surfaces without source XML or market mocks."""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import date
from hashlib import sha256
import json
from math import isfinite, sqrt
from typing import Mapping

import QuantLib as ql

from ingot.domain import ValuationContext
from ingot.domain.validation import _date
from ingot.conventions.indices import make_index, resolve_index
from ingot.errors import UnsupportedInputError
from ingot.market.native_inputs import DatedCurve
from ingot.market.native_recipes import _ql_curve
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from .calibration_grid import BoundOptionletCurves, ResolvedOptionletConventions
from .contracts import CapFloorContract, CapFloorOptionlet
from .conventions import _qldate, _calendar, _period, _day_counter
from .helpers import _native_helper
from .native_calibration_types import (
    CapFloorVolQuote, CapFloorVolRecipe, CapFloorInterpolation,
    CapFloorCurveBinding, CapFloorVolQuoteReceipt, NativeCapFloorCalibration,
    NativeOvernightOptionletDiagnostic,
)
from .overnight import forward_overnight_optionlet, overnight_optionlet_history
from .stripping import calibrate_bound_optionlets


def _bind_curves(*, asof: date, recipe: CapFloorVolRecipe,
                 curves: Mapping[str,DatedCurve]):
    _date(asof,"cap/floor calibration asof")
    if not isinstance(curves,Mapping):
        raise TypeError("materialized DatedCurve mapping is required")
    currency=resolve_index(recipe.index).currency
    mapped={}
    identities={}
    for curve_id in recipe.dependency_ids:
        curve=curves.get(curve_id)
        if not isinstance(curve,DatedCurve):
            raise UnsupportedInputError(f"cap/floor dependency {curve_id!r} is not a materialized DatedCurve")
        if curve.curve_id!=curve_id or curve.currency!=currency:
            raise ValueError(f"cap/floor dependency {curve_id!r} has incorrect curve identity/currency")
        identities[curve_id]=curve.resolve(asof).source_identity
        mapped[curve_id]=_ql_curve(curve)
    roles=(("pricing_discount",recipe.pricing_discount_id),("projection",recipe.projection_id),
           ("stripping_discount",recipe.stripping_discount_id))
    bindings=tuple(CapFloorCurveBinding(role=role,curve_id=key,source_identity=identities[key]) for role,key in roles)
    context=BoundOptionletCurves(asof=asof,pricing_discount=mapped[recipe.pricing_discount_id],
        projection=mapped[recipe.projection_id],stripping_discount=mapped[recipe.stripping_discount_id])
    return context,bindings


def _resolved(recipe: CapFloorVolRecipe):
    index=resolve_index(recipe.index)
    interpolation=recipe.interpolation
    return ResolvedOptionletConventions(index=recipe.index,rate_period=index.tenor or "1D",
        calendar=recipe.calendar,business_day_convention=recipe.business_day_convention,
        day_counter=recipe.day_count,settlement_days=recipe.settlement_days,
        input_type=recipe.quote_kind,input_model=recipe.input_model,input_displacement=recipe.input_displacement,
        output_model=recipe.output_model,output_displacement=recipe.output_displacement,
        interpolate_on=interpolation.interpolate_on,time_interpolation=interpolation.time,
        strike_interpolation=interpolation.strike,at_par_coupons=recipe.at_par_coupons,
        allow_extrapolation=recipe.allow_extrapolation,rate_computation_period=recipe.rate_computation_period)


def _verify_returned_surface(*, context, spec, surface, premiums):
    """Reprice the actual returned surface on the same native helper geometry."""
    if not premiums:
        return ()
    asof=context.asof
    qasof=_qldate(asof)
    calendar=_calendar(spec.calendar)
    dc=_day_counter(spec.day_counter)
    discount=context.stripping_discount
    verified=[]
    with source_curve_ql_state(asof,at_par_coupons=spec.at_par_coupons):
        index=make_index(spec.index,tenor=spec.rate_period,forwarding_curve=context.projection)
        for premium in premiums:
            helper=_native_helper(index,_period(premium.expiry),premium.strike,qasof,calendar)
            option=ql.Option.Put if helper.atmRate(discount)>premium.strike else ql.Option.Call
            coupons=tuple(ql.as_floating_rate_coupon(cf) for cf in helper.floatingLeg())
            if tuple(c.fixingDate().to_date() for c in coupons)!=premium.fixing_dates:
                raise ValueError("native surface helper fixing geometry differs from stripping receipt")
            total=0.0
            for coupon in coupons:
                fixing=coupon.fixingDate()
                vol=surface.volatility(fixing.to_date(),premium.strike)
                stddev=vol*sqrt(max(0.,dc.yearFraction(qasof,fixing)))
                forward=float(coupon.indexFixing())
                rate=(ql.bachelierBlackFormula(option,premium.strike,forward,stddev)
                      if spec.output_model=="Normal" else
                      ql.blackFormula(option,premium.strike,forward,stddev,1.,spec.output_displacement))
                total+=float(coupon.nominal())*float(coupon.accrualPeriod())*float(discount.discount(coupon.date()))*float(rate)
            if (not isfinite(total)
                    or abs(total-premium.target_unit_premium)>max(1e-8,abs(premium.target_unit_premium)*1e-10)):
                raise UnsupportedInputError("returned native optionlet surface failed helper premium reconciliation")
            verified.append(replace(premium,fitted_unit_premium=total))
    return tuple(verified)


def calibrate_capfloor(*, asof: date, recipe: CapFloorVolRecipe,
                       curves: Mapping[str,DatedCurve]) -> NativeCapFloorCalibration:
    """Fit a typed native surface from three independently identified roles.

    Direct quotes report node equality, not fictitious cap premium residuals.
    Term quotes report the actual unit helper target and repricing receipt.
    """
    if not isinstance(recipe,CapFloorVolRecipe):
        raise TypeError("CapFloorVolRecipe is required")
    context,bindings=_bind_curves(asof=asof,recipe=recipe,curves=curves)
    resolved=_resolved(recipe)
    grid=recipe.grid
    surface,premiums=calibrate_bound_optionlets(curves=context,grid=grid,
        spec=resolved,collect_receipts=True)
    premiums=_verify_returned_surface(context=context,spec=resolved,surface=surface,premiums=premiums)
    indexed={(row.expiry,row.strike):row for row in premiums}
    receipts=[]
    for i,expiry in enumerate(grid.expiries):
        for j,strike in enumerate(grid.strikes):
            quote_id,vol=grid.quote_ids[i][j],grid.volatilities[i][j]
            if recipe.quote_kind=="OptionletVolatilities":
                fixing=surface.fixing_dates[i]
                matched=surface.volatility(fixing,strike)
                if abs(matched-vol)>1e-12:
                    raise ValueError("direct native optionlet quote does not match its own fixing node")
                row=CapFloorVolQuoteReceipt(quote_id=quote_id,expiry=expiry,strike=strike,
                    quoted_volatility=vol,fixing_dates=(fixing,),target_unit_premium=None,
                    fitted_unit_premium=None,fitted_node_volatility=matched)
            else:
                premium=indexed[(expiry,strike)]
                row=CapFloorVolQuoteReceipt(quote_id=quote_id,expiry=expiry,strike=strike,
                    quoted_volatility=vol,fixing_dates=premium.fixing_dates,
                    target_unit_premium=premium.target_unit_premium,
                    fitted_unit_premium=premium.fitted_unit_premium,fitted_node_volatility=None)
            receipts.append(row)
    identity=sha256(json.dumps({
        "asof":asof.isoformat(),"surface_id":recipe.surface_id,"conventions":asdict(resolved),
        "grid":asdict(grid),"curves":[asdict(row) for row in bindings],
    },sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    return NativeCapFloorCalibration(surface_id=recipe.surface_id,asof=asof,recipe=recipe,
        source_identity=identity,curve_bindings=bindings,surface=surface,quote_receipts=tuple(receipts))


def native_overnight_optionlet_diagnostic(*, calibration: NativeCapFloorCalibration,
                                         curves: Mapping[str,DatedCurve],
                                         contract: CapFloorContract,
                                         optionlet: CapFloorOptionlet,
                                         historical_fixings: Mapping[date, float] | None = None) -> NativeOvernightOptionletDiagnostic:
    """Evaluate one explicit O/N coupon with the same native engine.

    The pricing discount is distinct from the stripping dependency.
    Rebinding a changed market to a frozen quote receipt is rejected.
    """
    if (not isinstance(calibration,NativeCapFloorCalibration)
            or not isinstance(contract,CapFloorContract)
            or not isinstance(optionlet,CapFloorOptionlet)):
        raise TypeError("typed calibration, contract and optionlet required")
    if (not contract.overnight or contract.index!=calibration.recipe.index
            or optionlet not in contract.optionlets or contract.index_override is not None):
        raise UnsupportedInputError("diagnostic requires selected native overnight coupon and surface")
    asof=calibration.asof
    bound,bindings=_bind_curves(asof=asof,recipe=calibration.recipe,curves=curves)
    if bindings!=calibration.curve_bindings:
        raise ValueError("diagnostic curves differ from calibrated dependency identities")
    with source_curve_ql_state(asof,at_par_coupons=calibration.recipe.at_par_coupons):
        index=make_index(contract.index,forwarding_curve=bound.projection)
        start,end=_qldate(optionlet.coupon_start),_qldate(optionlet.coupon_end)
        if (contract.fixing_days!=index.fixingDays()
                or abs(optionlet.coupon_accrual-_day_counter(contract.coupon_day_count).yearFraction(start,end))>1e-12
                or abs(optionlet.index_accrual-index.dayCounter().yearFraction(start,end))>1e-12):
            raise ValueError("diagnostic coupon accrual/fixing terms differ from native index geometry")
        supplied = {} if historical_fixings is None else historical_fixings
        if not isinstance(supplied,Mapping) or any(type(day) is not date or day > asof for day in supplied):
            raise ValueError("historical fixings require calendar dates no later than asof")
        with overnight_optionlet_history(index, supplied):
            fwd,vol,effective,rate=forward_overnight_optionlet(
                ValuationContext(asof=asof,base_currency=contract.currency),contract,optionlet,index,
                calibration.surface)
        df=float(bound.pricing_discount.discount(_qldate(optionlet.pay_date)))
        pv=contract.position*optionlet.notional*optionlet.coupon_accrual*rate*df
    if (not all(isfinite(value) for value in (fwd,vol,effective,rate,df,pv))
            or df<=0 or not 0.<=effective<=vol):
        raise ValueError("nonfinite native overnight optionlet diagnostic")
    return NativeOvernightOptionletDiagnostic(first_fixing_date=optionlet.first_fixing_date,
        last_fixing_date=optionlet.fixing_date,payment_date=optionlet.pay_date,
        forward_rate=fwd,quote_volatility=vol,effective_volatility=effective,
        option_rate=rate,discount_factor=df,signed_pv=pv)


__all__ = ["CapFloorVolQuote","CapFloorVolRecipe","CapFloorInterpolation",
    "CapFloorCurveBinding","CapFloorVolQuoteReceipt","NativeCapFloorCalibration",
    "NativeOvernightOptionletDiagnostic","calibrate_capfloor","native_overnight_optionlet_diagnostic"]
