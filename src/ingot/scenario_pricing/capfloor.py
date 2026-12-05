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


Curve = ContinuousCurveView | ModelClockCurveView


@dataclass(frozen=True, slots=True)
class CapFloorPathValues:
    """Ex-dividend USD marks and optionlet payment ledger in [date,path] order."""
    dates: tuple[date, ...]
    values: np.ndarray
    paid_cashflows: np.ndarray
    identity: ScenarioIdentity
    trade_id: str
    volatility_convention: str
    source_surface: str
    source_sha256: tuple[tuple[str,str], ...]
    discount_curve_provenance: str
    projection_curve_provenance: str
    scope: str = "USD single-rate path pricing diagnostic; not original EUR multicurrency XVA"

    def __post_init__(self):
        dates = tuple(self.dates)
        shape = (len(dates), len(self.identity.path_ids))
        if (not dates or dates[0] != self.identity.clock_reference_date
                or not self.trade_id or self.identity.base_currency != "USD"
                or not self.volatility_convention or not self.source_surface
                or not self.discount_curve_provenance or not self.projection_curve_provenance
                or "diagnostic" not in self.scope):
            raise ValueError("USD cap/floor marks require identity, trade and volatility provenance")
        values = np.array(self.values, dtype=float, copy=True)
        paid = np.array(self.paid_cashflows, dtype=float, copy=True)
        if (values.shape != shape or paid.shape != shape or not np.isfinite(values).all()
                or not np.isfinite(paid).all()):
            raise ValueError("cap/floor values and paid cashflows must be finite [date,path]")
        values.setflags(write=False); paid.setflags(write=False)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "paid_cashflows", paid)
        hashes=tuple((str(name),str(digest)) for name,digest in self.source_sha256)
        if (not hashes or len({name for name,_ in hashes}) != len(hashes)
                or any(len(digest) != 64 for _,digest in hashes)):
            raise ValueError("cap/floor source SHA-256 provenance is required")
        object.__setattr__(self,"source_sha256",hashes)


def capfloor_to_trade_mark_cube(result: CapFloorPathValues) -> TradeMarkCube:
    """Adapt USD path values into canonical raw exposure-cube order."""
    return TradeMarkCube((result.trade_id,), result.dates,
        (tuple(map(tuple, result.values.T)),), "USD", result.identity.day_counter,
        result.identity.path_ids, result.identity)


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _model_clock_view(curve: ql.YieldTermStructure, asof: date,
                      role: str, source_digest: str) -> ModelClockCurveView:
    """Retain a selected QL source curve on the canonical ACT/365F clock."""
    if curve.referenceDate() != ql.Date.from_date(asof):
        raise ValueError(f"{role} curve reference date differs from raw Exposure as-of")
    dates = tuple(_pydate(node[0]) for node in curve.nodes())
    discounts = tuple(float(node[1]) for node in curve.nodes())
    times = tuple(float(value) for value in curve.times())
    if (not dates or len(dates) != len(discounts) or len(dates) != len(times)
            or dates[0] != asof or discounts[0] != 1.0):
        raise ValueError(f"{role} source curve has invalid dated nodes")
    day_counter = curve.dayCounter()
    q_asof = ql.Date.from_date(asof)
    def source_time(day: date) -> float:
        return float(day_counter.yearFraction(q_asof, ql.Date.from_date(day)))
    source_knots = tuple(zip(times, discounts))
    provenance = f"market:{role}:{sha256(repr((source_digest,dates,source_knots)).encode()).hexdigest()}"
    source = ContinuousCurveView(asof, day_counter.name(), "LogLinearDiscount",
        float(curve.maxTime()), provenance, source_time,
        lambda time: float(curve.discount(float(time), True)), source_knots)
    return ModelClockCurveView(source, tuple(zip(dates,discounts)), "ACT/365F")


def exposure_capfloor_scenario_curves(assembly, dates) -> tuple[Curve,Curve]:
    """Build role-bound USD-IN-EUR discount and USD3M projection views.

    The exact mappings must come from the pricing selector in the checked raw
    Exposure assembly. Their date nodes and interpolation are inherited from
    those selected QL curves, then clock-mapped to ACT/365F for LGM paths.
    """
    from ingot.market_builders.exposure_assembly import ExposureMarketAssembly
    from ingot.products.raw_capfloor import read_raw_usd_capfloor_case
    if not isinstance(assembly, ExposureMarketAssembly) or "CapFloor" not in assembly.product_types:
        raise TypeError("source-bound Exposure cap/floor market assembly required")
    case = read_raw_usd_capfloor_case(assembly.entrypoint)
    if assembly.asof != case.asof or assembly.cubic_optionlet_diagnostic is None:
        raise ValueError("Exposure assembly lacks matching source cap/floor surface")
    pricing = assembly.roles.get("pricing")
    if pricing is None:
        raise ValueError("selected pricing market role is required")
    discount_mapping = pricing.selector.objects.get("DiscountingCurves")
    projection_mapping = pricing.selector.objects.get("IndexForwardingCurves")
    if (discount_mapping is None or projection_mapping is None
            or discount_mapping.values.get("USD") != "Yield/USD/USD-IN-EUR"
            or projection_mapping.values.get("USD-LIBOR-3M") != "Yield/USD/USD3M"
            or case.pricing_discount_curve_id != "Yield/USD/USD-IN-EUR"
            or case.projection_curve_id != "Yield/USD/USD3M"):
        raise ValueError("pricing role must select USD-IN-EUR discount and USD3M projection")
    if ("USD" not in pricing.discount_curves
            or "USD-LIBOR-3M" not in pricing.index_curves):
        raise ValueError("selected pricing market lacks USD curves")
    dates = tuple(dates)
    if not dates or dates[0] != case.asof or any(b <= a for a,b in zip(dates,dates[1:])):
        raise ValueError("scenario curve dates must increase from original Exposure as-of")
    digest = repr(sorted(assembly.source_sha256.items()))
    discount = _model_clock_view(pricing.discount_curves["USD"],case.asof,
                                  "USD-IN-EUR",digest)
    projection = _model_clock_view(pricing.index_curves["USD-LIBOR-3M"],case.asof,
                                    "USD3M",digest)
    for curve in (discount,projection):
        for day in dates:
            curve.discount_date(day)
    return discount,projection


def _bachelier(forward: np.ndarray, strike: float, stddev: float, call: bool) -> np.ndarray:
    if stddev <= 0:
        return np.maximum(forward-strike,0.0) if call else np.maximum(strike-forward,0.0)
    z = (forward-strike)/stddev
    cdf = .5*(1.0+np.vectorize(erf)(z/sqrt(2.0)))
    density = np.exp(-.5*z*z)/sqrt(2.0*np.pi)
    return ((forward-strike)*cdf+stddev*density if call
            else (strike-forward)*(1.0-cdf)+stddev*density)


def _source_capfloor_vol_decay(case: RawUsdCapFloorCase) -> tuple[Path,str]:
    """Read the selected simulation config's cap/floor volatility decay mode."""
    ore_path = case.source_paths[0]
    root = ET.parse(ore_path).getroot()
    analytics = root.findall("./Analytics/Analytic[@type='simulation']")
    if len(analytics) != 1:
        raise ValueError("one selected simulation analytic is required for cap/floor vol decay")
    analytic = analytics[0]
    active = analytic.findall("./Parameter[@name='active']")
    selected = analytic.findall("./Parameter[@name='simulationConfigFile']")
    if (len(active) != 1 or (active[0].text or "").strip().upper() != "Y"
            or len(selected) != 1 or not (selected[0].text or "").strip()):
        raise ValueError("active simulation analytic must select one simulation config")
    filename = (selected[0].text or "").strip()
    if Path(filename).name != filename or filename in {".", ".."}:
        raise ValueError("simulationConfigFile must be a file in the selected raw Input directory")
    simulation_path = (ore_path.parent / filename).resolve()
    if simulation_path.parent != ore_path.parent.resolve() or not simulation_path.is_file():
        raise ValueError("selected simulation config must resolve within the raw Input directory")
    simulation = ET.parse(simulation_path).getroot()
    vol_groups = simulation.findall(".//CapFloorVolatilities")
    if len(vol_groups) != 1:
        raise ValueError("one cap/floor volatility simulation config is required")
    decay_nodes = vol_groups[0].findall("./ReactionToTimeDecay")
    if len(decay_nodes) != 1 or not (decay_nodes[0].text or "").strip():
        raise ValueError("one explicit cap/floor ReactionToTimeDecay is required")
    return simulation_path, (decay_nodes[0].text or "").strip()


def _constant_variance_source_vol(surface, asof: date, observation: date,
                                  fixing: date, strike: float,
                                  decay_mode: str) -> float:
    """Query the raw source surface using ConstantVariance remaining tenor.

    QuantExt DynamicOptionletVolatilityStructure forwards ``optionTime``
    directly to its source surface in ``volatilityImpl``. Therefore the raw
    source query is ``asof + (fixing - observation)``, not the original
    contractual fixing date. The Bachelier standard deviation also uses the
    remaining time from observation to fixing.

    This implements only the source-volatility decay convention for the USD
    diagnostic, not full native scenario valuation. Other decay modes are
    rejected rather than silently treated as ConstantVariance.
    """
    if not asof <= observation < fixing:
        raise ValueError("dynamic normal vol needs an observation before its fixing")
    if decay_mode != "ConstantVariance":
        raise ValueError("USD cap/floor path diagnostic supports ConstantVariance decay only")
    remaining = fixing - observation
    source_expiry = asof + timedelta(days=remaining.days)
    return float(surface.volatility(source_expiry,strike,extrapolate=True))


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


def price_exposure_capfloor_paths(assembly, paths: ScenarioPaths,
                                  params: LGMParams,
                                  *, historical_fixings: Mapping[date,float] | None = None
                                  ) -> tuple[CapFloorPathValues,...]:
    """Price all original Exposure cap/floor/collar trades on one path set."""
    from ingot.market_builders.exposure_assembly import ExposureMarketAssembly
    from ingot.products.raw_capfloor import read_raw_usd_capfloor_case
    if not isinstance(assembly, ExposureMarketAssembly):
        raise TypeError("source-bound Exposure market assembly required")
    case = read_raw_usd_capfloor_case(assembly.entrypoint)
    from ingot.products.raw_capfloor_pricing import _source_fixings
    source_fixings, _fixings_digest = _source_fixings(case)
    if (historical_fixings is not None
            and dict(historical_fixings) != source_fixings):
        raise ValueError("historical fixings must exactly match the pinned raw source file")
    surface = assembly.cubic_optionlet_diagnostic
    if surface is None:
        raise ValueError("raw source cubic optionlet surface is required")
    discount,projection = exposure_capfloor_scenario_curves(
        assembly,paths.grid.calendar_dates)
    return tuple(price_capfloor_paths(case,trade.trade_id,paths,discount,projection,
        params,surface,historical_fixings=source_fixings) for trade in case.trades)
