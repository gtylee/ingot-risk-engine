"""USD cap/floor path diagnostic using source normal vols and LGM forwards.

The bounded adapter reads the raw cubic normal surface and maps the remaining
optionlet tenor onto its rolled source-term coordinate. Its LGM payment-measure
forward is a separate model convention, not native ORE scenario parity.
Projection and trade payment discounting retain separate source curve roles.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from math import erf, isfinite, sqrt
from pathlib import Path
from typing import Mapping

import numpy as np
import QuantLib as ql
import xml.etree.ElementTree as ET

from ingot.curve_views import ContinuousCurveView, ModelClockCurveView, curve_fingerprint
from ingot.products.raw_capfloor import RawUsdCapFloorCase
from ingot.exposure import TradeMarkCube
from ingot.simulation import (LGM1F, LGMParams, MultiCcyLgmParams, ScenarioPaths,
                              model_spec_fingerprint, parameter_fingerprint)
from ingot.scenario_identity import canonical_day_counter
from ingot.scenario_identity import ScenarioIdentity

from ingot.adapters.scenario_inputs.capfloor_types import CapFloorPathValues
from ingot.adapters.scenario_inputs.capfloor_market import (Curve, _pydate, _bachelier,
    _source_capfloor_vol_decay, _constant_variance_source_vol)

def price_capfloor_paths(case: RawUsdCapFloorCase, trade_id: str,
                         paths: ScenarioPaths, discount_curve: Curve,
                         projection_curve: Curve, params: LGMParams,
                         optionlet_surface,
                         *, historical_fixings: Mapping[date,float]) -> CapFloorPathValues:
    """Price one USD cap, floor or collar on supplied LGM paths.

    The source normal quote is queried at the rolled term coordinate for the
    remaining fixing tenor. Before fixing, the LGM payment-bond measure
    separately adjusts the forward. Combining this source market volatility
    with an LGM payment-measure forward is a bounded convention diagnostic,
    not a claim of full native ORE scenario parity.
    Coupon forecast dates use
    USD-LIBOR-3M at-par semantics, including the fixing/value-date roll at the
    adjusted accrual end.
    """
    if not isinstance(case, RawUsdCapFloorCase):
        raise TypeError("pinned raw cap/floor case is required")
    matches = [row for row in case.trades if row.trade_id == trade_id]
    if len(matches) != 1:
        raise ValueError("trade_id must select exactly one original raw contract")
    trade = matches[0]
    simulation_config_path, decay_mode = _source_capfloor_vol_decay(case)
    if decay_mode != "ConstantVariance":
        raise ValueError("USD cap/floor path diagnostic supports ConstantVariance decay only")
    raw_trade = [node for node in ET.parse(case.source_paths[1]).getroot().findall('./Trade')
                 if node.get('id') == trade_id]
    payer_nodes = (raw_trade[0].findall('./CapFloorData/LegData/Payer')
                   if len(raw_trade) == 1 else [])
    if len(payer_nodes) != 1 or (payer_nodes[0].text or '').strip().lower() != 'true':
        raise ValueError("original Exposure cap/floor path adapter supports Payer=true only")
    position = trade.position
    cap_strike = trade.cap_strike
    floor_strike = trade.floor_strike
    schedule_start, schedule_end, notional = trade.start, trade.end, trade.notional
    if (position not in {-1,1} or notional <= 0 or not isfinite(notional)
            or (cap_strike is None and floor_strike is None)):
        raise ValueError("supported cap/floor contract values are required")
    dates, times = paths.grid.calendar_dates, paths.grid.model_times
    identity = paths.identity
    asof = dates[0]
    if (identity.measure != "LGM" or identity.base_currency != "USD"
            or identity.measure_currency != "USD" or paths.base_currency != "USD"
            or paths.measure_currency != "USD" or set(paths.rate_states) != {"USD"}
            or paths.fx_spots or set(paths.curve_fingerprints) != {"USD"}
            or set(paths.model_fingerprints) != {"USD"}):
        raise ValueError("cap/floor path valuation requires one USD LGM-measure path set")
    if canonical_day_counter(identity.day_counter) != "ACT/365F":
        raise ValueError("pinned normal optionlet vols require an ACT/365F scenario clock")
    for curve in (discount_curve, projection_curve):
        if (curve.reference_date != asof or curve.day_counter != identity.day_counter
                or curve.time_from_date(asof) != 0.0):
            raise ValueError("USD curve clocks must match scenario reference date and identity")
        if any(abs(curve.time_from_date(day)-time)>1e-12 for day,time in zip(dates,times)):
            raise ValueError("curve date mapping differs from scenario grid")
    if paths.curve_fingerprints["USD"] != curve_fingerprint(
            discount_curve,dates,times):
        raise ValueError("trade discount curve differs from simulated path source")
    if paths.model_fingerprints["USD"] != parameter_fingerprint(params):
        raise ValueError("LGM parameters differ from simulated scenario paths")
    model_spec = MultiCcyLgmParams({"USD":params},{},((1.0,),))
    if paths.model_spec_fingerprint != model_spec_fingerprint(model_spec):
        raise ValueError("scenario model specification differs from single USD LGM")
    if params.model_reference_date not in (None,asof) or params.model_day_counter not in (None,identity.day_counter):
        raise ValueError("calibrated LGM clock differs from cap/floor scenario identity")
    if any(day > asof or not isfinite(float(value)) for day,value in historical_fixings.items()):
        raise ValueError("historical fixings must be finite and no later than as-of")
    required_dates = {asof}
    if schedule_start >= schedule_end or schedule_end <= asof:
        raise ValueError("cap/floor schedule must have a future end after scenario as-of")
    if optionlet_surface is None or not callable(getattr(optionlet_surface,"volatility",None)):
        raise ValueError("source optionlet volatility surface required")
    if (getattr(optionlet_surface,"asof",None) != case.asof
            or getattr(optionlet_surface,"source",None)
               != "pinned_raw_QuantExt_Cubic_Cubic_mathematical_diagnostic"):
        raise ValueError("pinned raw cubic normal optionlet surface required")
    shared = case.source_paths[4].parent
    expected_surface_hashes = {
        "curveconfig": sha256(case.source_paths[2].read_bytes()).hexdigest(),
        "conventions": sha256((shared/'conventions.xml').read_bytes()).hexdigest(),
        "market": sha256(case.source_paths[4].read_bytes()).hexdigest(),
    }
    if dict(getattr(optionlet_surface,"source_sha256",())) != expected_surface_hashes:
        raise ValueError("optionlet volatility surface differs from raw trade market sources")
    discount_source = (discount_curve.source.provenance
                       if isinstance(discount_curve,ModelClockCurveView)
                       else discount_curve.provenance)
    projection_source = (projection_curve.source.provenance
                         if isinstance(projection_curve,ModelClockCurveView)
                         else projection_curve.provenance)
    if (not discount_source.startswith("market:USD-IN-EUR:")
            or not projection_source.startswith("market:USD3M:")):
        raise ValueError("USD-IN-EUR trade discount and USD3M projection curve roles are required")

    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    old_at_par = ql.IborCoupon.usingAtParCoupons()
    try:
        settings.evaluationDate = ql.Date.from_date(asof)
        ql.IborCoupon.createAtParCoupons()
        calendar = ql.UnitedStates(ql.UnitedStates.Settlement)
        schedule = ql.Schedule(ql.Date.from_date(schedule_start),ql.Date.from_date(schedule_end),
            ql.Period("3M"),calendar,ql.ModifiedFollowing,ql.ModifiedFollowing,
            ql.DateGeneration.Forward,False)
        index = ql.USDLibor(ql.Period("3M"))
        coupons = tuple(ql.as_floating_rate_coupon(cf) for cf in ql.IborLeg(
            [notional],schedule,index,ql.Actual360(),ql.ModifiedFollowing,[2],[1.],[0.],
            withIndexedCoupons=False))
        active = tuple(c for c in coupons if c.date() > ql.Date.from_date(asof))
        if not active:
            raise ValueError("cap/floor has no future payable optionlets")
        grid_index = {day:i for i,day in enumerate(dates)}
        for coupon in active:
            fixing_day, pay_day = _pydate(coupon.fixingDate()),_pydate(coupon.date())
            if fixing_day > asof:
                required_dates.add(fixing_day)
            required_dates.add(pay_day)
            if fixing_day <= asof and fixing_day not in historical_fixings:
                raise ValueError(f"missing raw historical USD-LIBOR-3M fixing {fixing_day}")
        if not required_dates.issubset(set(dates)):
            raise ValueError("scenario grid must include every future fixing and payment date")

        model = LGM1F(params)
        rate_paths = paths.rate_states["USD"]
        expected_numeraires = np.vstack([
            model.numeraire(t,x,discount_curve)
            for t,x in zip(times,rate_paths)])
        if not np.allclose(paths.numeraires["USD"],expected_numeraires,
                           rtol=1e-12,atol=1e-12):
            raise ValueError("USD numeraire paths differ from the bound LGM state, parameters, or curve")
        npath = len(identity.path_ids)
        values = np.zeros((len(dates),npath)); paid = np.zeros_like(values)
        option_specs = []
        for is_cap,strike,leg_sign in (
            (True,cap_strike,1),
            (False,floor_strike,-1 if cap_strike is not None else 1)):
            if strike is None: continue
            option_specs.append((is_cap,float(strike),leg_sign))

        for coupon in active:
            fixing = _pydate(coupon.fixingDate())
            payment = _pydate(coupon.date())
            value_date = _pydate(index.valueDate(coupon.fixingDate()))
            # ORE's at-par forecast moves the adjusted accrual end backward by
            # the fixing lag, then forward by the index value-date lag.
            forecast_end = _pydate(index.valueDate(index.fixingDate(coupon.accrualEndDate())))
            accrual = float(coupon.accrualPeriod())
            index_accrual = float(index.dayCounter().yearFraction(
                ql.Date.from_date(value_date),ql.Date.from_date(forecast_end)))
            if forecast_end <= value_date or accrual <= 0 or index_accrual <= 0:
                raise ValueError("at-par index forecast dates or coupon accrual are invalid")
            fi = grid_index.get(fixing)
            if fixing <= asof:
                locked = np.full(npath,float(historical_fixings[fixing]))
                basis = 1.0
            else:
                basis = ((projection_curve.discount_date(value_date)
                          / projection_curve.discount_date(forecast_end))
                         / (discount_curve.discount_date(value_date)
                            / discount_curve.discount_date(forecast_end)))
                if not isfinite(basis) or basis <= 0:
                    raise ValueError("USD3M projection basis must be finite and positive")
                if fi is None: raise ValueError("future fixing is absent from scenario grid")
                ftime = times[fi]
                xv = rate_paths[fi]
                pv = model.conditional_bond(ftime,discount_curve.time_from_date(value_date),xv,discount_curve)
                pe = model.conditional_bond(ftime,discount_curve.time_from_date(forecast_end),xv,discount_curve)
                locked = (basis*pv/pe-1.0)/index_accrual
            if not np.isfinite(locked).all():
                raise ValueError("scenario fixed index rate must be finite")
            for di,(day,t) in enumerate(zip(dates,times)):
                if day > payment:
                    continue
                pay_time = discount_curve.time_from_date(payment)
                x = rate_paths[di]
                if day >= fixing:
                    forward = locked
                    pay_bond = (None if day == payment else
                                model.conditional_bond(t,pay_time,x,discount_curve))
                    for is_cap,strike,leg_sign in option_specs:
                        payoff = (np.maximum(forward-strike,0.0) if is_cap
                                  else np.maximum(strike-forward,0.0))
                        amount = position*leg_sign*notional*accrual*payoff
                        if day == payment:
                            paid[di] += amount
                        else:
                            values[di] += amount*pay_bond
                    if day == payment:
                        continue
                else:
                    vtime = discount_curve.time_from_date(value_date)
                    etime = discount_curve.time_from_date(forecast_end)
                    ftime = discount_curve.time_from_date(fixing)
                    ptime = pay_time
                    if not (t <= ftime <= vtime < etime and ptime >= ftime):
                        raise ValueError("cap/floor fixing, value, accrual end and payment ordering is invalid")
                    pv = model.conditional_bond(t,vtime,x,discount_curve)
                    pe = model.conditional_bond(t,etime,x,discount_curve)
                    variance = model.zeta(ftime)-model.zeta(t)
                    adjustment = np.exp((model.H(etime)-model.H(vtime))
                        *(model.H(etime)-model.H(ptime))*variance)
                    forward = (basis*pv/pe*adjustment-1.0)/index_accrual
                    pay_bond = model.conditional_bond(t,ptime,x,discount_curve)
                    for is_cap,strike,leg_sign in option_specs:
                        vol = _constant_variance_source_vol(optionlet_surface,asof,day,
                                                            fixing,strike,decay_mode)
                        if not isfinite(vol) or vol < 0:
                            raise ValueError("source normal optionlet volatility must be finite and non-negative")
                        unit = _bachelier(forward,strike,vol*sqrt(max(ftime-t,0.0)),is_cap)
                        values[di] += position*leg_sign*notional*accrual*pay_bond*unit
        if not np.isfinite(values).all() or not np.isfinite(paid).all():
            raise ValueError("cap/floor path marks must remain finite")
        surface_source = str(getattr(optionlet_surface,"source",type(optionlet_surface).__qualname__))
        source_files = tuple((str(path),digest) for path,digest in
                             zip(case.source_paths,case.source_sha256))
        conventions_path = case.source_paths[4].parent/'conventions.xml'
        source_files += ((str(conventions_path),sha256(conventions_path.read_bytes()).hexdigest()),)
        source_files += ((str(simulation_config_path),
                          sha256(simulation_config_path.read_bytes()).hexdigest()),)
        discount_provenance = (discount_curve.source.provenance
                               if isinstance(discount_curve,ModelClockCurveView)
                               else discount_curve.provenance)
        projection_provenance = (projection_curve.source.provenance
                                 if isinstance(projection_curve,ModelClockCurveView)
                                 else projection_curve.provenance)
        return CapFloorPathValues(tuple(dates),values,paid,identity,trade_id,
            "ConstantVariance remaining-tenor raw-source normal vols; LGM payment-measure forwards (USD diagnostic)",
            surface_source,
            source_files,discount_provenance,projection_provenance)
    finally:
        settings.evaluationDate = old_date
        if old_at_par: ql.IborCoupon.createAtParCoupons()
        else: ql.IborCoupon.createIndexedCoupons()
