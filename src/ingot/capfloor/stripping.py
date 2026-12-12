"""Source normal optionlet surfaces: direct quotes or calibrated term-vol helpers."""
from __future__ import annotations
from math import sqrt
from typing import Mapping
import QuantLib as ql
from .helpers import _native_helper
from .cubic_stripping import strip_cubic_normal_optionlets
from ingot.errors import UnsupportedInputError
from ingot.conventions.indices import make_index, resolve_index
from .conventions import _calendar, _convention, _day_counter, _period, _qldate, _pydate
from .quotes import CapFloorCalibrationSpec, _quote_rows, source_shift_quote
from .surface import CapFloorMarket, NormalOptionletSurface, OptionletSurface, _LinearOptionletAdapter
from .overnight import direct_overnight_fixing_dates
from .calibration_grid import (
    BoundOptionletCurves, NormalizedCapFloorGrid, ResolvedOptionletConventions, HelperPremiumReceipt,
)


def _strip_native_linear(*, index: ql.IborIndex, grid: NormalizedCapFloorGrid, asof: ql.Date,
                         calendar: ql.Calendar, day_counter: ql.DayCounter,
                         discount_curve: ql.YieldTermStructure, input_volatility_type="Normal",
                         input_shift=0.0, output_volatility_type="Normal", output_shift=0.0,
                         collect_receipts=False) -> tuple[tuple[ql.Date,...], tuple[tuple[float,...],...],
                                                          tuple[HelperPremiumReceipt,...]]:
    """Recover optionlet vols from configured term-vol helper prices.

    For each expiry/strike the configured term quote is repriced on the helper
    schedule with a flat normal volatility. Bisection then finds a terminal
    optionlet volatility whose cumulative helper price matches that target;
    the bootstrapped surface is checked by repricing the same helper. The
    helper intentionally uses the index value date and excludes its first
    caplet, matching the implemented ORE helper convention.
    """
    expiries, strikes = grid.expiries, grid.strikes
    premiums: list[HelperPremiumReceipt] = []
    discount_handle = ql.YieldTermStructureHandle(discount_curve)
    pillar_dates: list[ql.Date] = []
    pillar_rows: list[list[float]] = [[] for _ in strikes]
    sample_dates: list[ql.Date] = []
    for i, expiry in enumerate(expiries):
        tenor = _period(expiry)
        helper = _native_helper(index, tenor, strikes[0], asof, calendar)
        coupons = tuple(ql.as_floating_rate_coupon(cf) for cf in helper.floatingLeg())
        if not coupons:
            raise UnsupportedInputError(f"cap/floor helper {expiry} has no remaining caplets")
        for coupon in coupons:
            fixing = coupon.fixingDate()
            if fixing not in sample_dates:
                sample_dates.append(fixing)
        pillar = coupons[-1].fixingDate()
        if pillar_dates and pillar <= pillar_dates[-1]:
            raise UnsupportedInputError("cap/floor helper pillars must increase strictly")
        pillar_dates.append(pillar)
        for j, strike in enumerate(strikes):
            atm_helper = _native_helper(index, tenor, strike, asof, calendar)
            atm = float(atm_helper.atmRate(discount_curve))
            helper_type = ql.CapFloor.Floor if atm > strike else ql.CapFloor.Cap
            helper = _native_helper(index, tenor, strike, asof, calendar, helper_type)
            quote_vol = grid.volatilities[i][j]
            if input_volatility_type == "Normal":
                flat_vol = ql.ConstantOptionletVolatility(asof, calendar, ql.Following,
                                                           quote_vol, day_counter, ql.Normal)
                helper.setPricingEngine(ql.BachelierCapFloorEngine(
                    discount_handle, ql.OptionletVolatilityStructureHandle(flat_vol)))
            else:
                flat_vol = ql.ConstantOptionletVolatility(asof, calendar, ql.Following,
                    quote_vol, day_counter, ql.ShiftedLognormal, input_shift)
                helper.setPricingEngine(ql.BlackCapFloorEngine(discount_handle,
                    ql.OptionletVolatilityStructureHandle(flat_vol), input_shift))
            target = float(helper.NPV())

            fixing_times = [day_counter.yearFraction(asof, c.fixingDate()) for c in coupons]
            forwards = [float(c.indexFixing()) for c in coupons]
            discounts = [float(discount_curve.discount(c.date())) for c in coupons]
            accruals = [float(c.accrualPeriod()) * float(c.nominal()) for c in coupons]
            def candidate(last_vol: float) -> float:
                known_count = len(pillar_rows[j])
                nodes_t = [day_counter.yearFraction(asof, d) for d in pillar_dates[:known_count + 1]]
                node_v = [pillar_rows[j][k] for k in range(known_count)] + [last_vol]
                total = 0.0
                for t, fwd, df, accrual in zip(fixing_times, forwards, discounts, accruals):
                    if t <= nodes_t[0]:
                        vol = node_v[0]
                    else:
                        hi = next((n for n, x in enumerate(nodes_t) if x >= t), len(nodes_t) - 1)
                        lo = max(0, hi - 1)
                        w = (t - nodes_t[lo]) / (nodes_t[hi] - nodes_t[lo]) if hi != lo else 0.0
                        vol = node_v[lo] + w * (node_v[hi] - node_v[lo])
                    stddev = vol * sqrt(max(t, 0.0))
                    option = ql.Option.Call if helper_type == ql.CapFloor.Cap else ql.Option.Put
                    if output_volatility_type == "Normal":
                        rate = ql.bachelierBlackFormula(option, strike, fwd, stddev)
                    else:
                        rate = ql.blackFormula(option, strike, fwd, stddev, 1., output_shift)
                    total += accrual * df * float(rate)
                return total
            low, high = 0.0, max(0.01, quote_vol * 4.0)
            while candidate(high) < target and high < 5.0:
                high *= 2.0
            if candidate(low) > target or candidate(high) < target:
                raise UnsupportedInputError(f"cannot bootstrap native cap/floor helper {expiry} strike {strike:g}")
            for _ in range(100):
                mid = 0.5 * (low + high)
                if candidate(mid) < target:
                    low = mid
                else:
                    high = mid
            stripped = 0.5 * (low + high)
            repriced = candidate(stripped)
            residual = abs(repriced - target)
            if residual > max(1.0e-8, abs(target) * 1.0e-10):
                raise UnsupportedInputError(
                    f"native cap/floor quote did not reprice at {expiry} strike {strike:g}: {residual:g}"
                )
            pillar_rows[j].append(stripped)
            if collect_receipts:
                premiums.append(HelperPremiumReceipt(expiry,strike,
                    tuple(_pydate(c.fixingDate()) for c in coupons),target,repriced))
    ordered_samples = tuple(sorted(sample_dates))
    sample_rows = []
    for fixing in ordered_samples:
        t = day_counter.yearFraction(asof, fixing)
        nodes_t = [day_counter.yearFraction(asof, d) for d in pillar_dates]
        row = []
        for j in range(len(strikes)):
            vals = pillar_rows[j]
            if t <= nodes_t[0]:
                row.append(vals[0]); continue
            hi = next((n for n, x in enumerate(nodes_t) if x >= t), len(nodes_t) - 1)
            lo = max(0, hi - 1)
            w = (t - nodes_t[lo]) / (nodes_t[hi] - nodes_t[lo]) if hi != lo else 0.0
            row.append(vals[lo] + w * (vals[hi] - vals[lo]))
        sample_rows.append(tuple(row))
    return ordered_samples, tuple(sample_rows), tuple(premiums)


def build_optionlet_market(snapshot: object, built_market: object, spec: CapFloorCalibrationSpec) -> CapFloorMarket:
    """Resolve source-bound direct normal optionlets or strip term volatilities.

    Linear stripping maps source helper prices into the explicitly bound
    normal/Black output convention. Direct surfaces retain the quote convention. The native
    source adapter follows ORE's independent interpolation/continuation
    policies; caller-constructed specs default to no extrapolation.
    """
    if getattr(snapshot, "asof", None) != getattr(built_market, "asof", None):
        raise ValueError("snapshot and built market as-of dates differ")
    index_key = spec.index.upper()
    try:
        index_convention = resolve_index(index_key) if spec.rate_period=="1D" else resolve_index(index_key, tenor=spec.rate_period)
    except ValueError as exc:
        raise UnsupportedInputError(
            f"unsupported cap/floor index and rate period {spec.index}/{spec.rate_period}: {exc}"
        ) from exc
    if index_convention.overnight and spec.input_type!="OptionletVolatilities":
        raise UnsupportedInputError("overnight term-vol stripping is unsupported")
    try:
        pricing_discount = built_market.discount_curves[index_convention.currency]
        discount_curve = pricing_discount
        forward_curve = built_market.forwarding_curves[index_key]
    except KeyError as exc:
        raise UnsupportedInputError(f"missing explicit discount/forward curve for cap/floor index {spec.index!r}") from exc
    if spec.stripping_discount_reference is not None:
        ccy=index_convention.currency
        curve_id=spec.stripping_discount_reference.rsplit("/",1)[-1]
        pricing_id=getattr(snapshot,"currency_discount_curves",{}).get(ccy)
        pricing_evidence=getattr(built_market,"provenance",{}).get(f"discount:{ccy}",{})
        selected=getattr(snapshot,"capfloor_stripping_curves",{}).get(index_key)
        evidence=getattr(built_market,"provenance",{}).get(f"capfloor-stripping:{index_key}",{})
        if (pricing_evidence.get("curve_id")!=pricing_id
                or pricing_evidence.get("source_sha256")!=getattr(snapshot,"source_sha256",None)
                or selected!=curve_id or evidence.get("curve_id")!=curve_id
                or evidence.get("object_reference")!=spec.stripping_discount_reference
                or evidence.get("source_sha256")!=getattr(snapshot,"source_sha256",None)
                or index_key not in getattr(built_market,"capfloor_stripping_curves",{})):
            raise UnsupportedInputError("cap/floor stripping DiscountCurve does not bind the built source stripping/pricing roles")
        discount_curve=built_market.capfloor_stripping_curves[index_key]
    if spec.projection_reference is not None:
        curve_id=spec.projection_reference.rsplit("/",1)[-1]
        selected=getattr(snapshot,"index_forward_curves",{}).get(index_key)
        evidence=getattr(built_market,"provenance",{}).get(f"forward:{index_key}",{})
        if (selected!=curve_id or evidence.get("curve_id")!=curve_id
                or evidence.get("object_reference")!=spec.projection_reference
                or evidence.get("source_sha256")!=getattr(snapshot,"source_sha256",None)):
            raise UnsupportedInputError("cap/floor projection reference does not bind the built source index curve")
    curves = BoundOptionletCurves(asof=snapshot.asof, pricing_discount=pricing_discount,
        projection=forward_curve, stripping_discount=discount_curve,
        index_override=getattr(built_market, "index_overrides", {}).get(index_key))
    surface = build_bound_source_optionlets(curves=curves, quotes=snapshot.quote_values, spec=spec)
    return CapFloorMarket({index_key: surface}, {index_key: surface.provenance})


def build_bound_source_optionlets(*, curves: BoundOptionletCurves, quotes: Mapping[str, float],
                                   spec: CapFloorCalibrationSpec) -> OptionletSurface:
    """Build optionlets from already bound source curves and quotes."""
    expiries, points = _quote_rows(quotes, spec)
    grid = NormalizedCapFloorGrid.from_points(expiries=expiries, points=points)
    shift, shift_key = source_shift_quote(quotes, spec)
    output_type = spec.effective_volatility_type
    output_shift = spec.effective_displacement(shift)
    if output_type != "Normal":
        output_type = "ShiftedLognormal" if output_shift > 0 else "Lognormal"
    resolved = ResolvedOptionletConventions(
        index=spec.index.upper(), rate_period=spec.rate_period, calendar=spec.calendar,
        business_day_convention=spec.business_day_convention, day_counter=spec.day_counter,
        settlement_days=spec.settlement_days, input_type=spec.input_type,
        input_model=spec.volatility_type, input_displacement=shift,
        output_model=output_type, output_displacement=output_shift,
        interpolate_on=spec.interpolate_on, time_interpolation=spec.time_interpolation,
        strike_interpolation=spec.strike_interpolation, at_par_coupons=spec.at_par_coupons,
        allow_extrapolation=spec.allow_extrapolation, rate_computation_period=spec.rate_computation_period,
        source_direct_ore_compatibility=True, calibration_quote_ids=(shift_key,) if shift_key else (),
    )
    surface, _ = calibrate_bound_optionlets(curves=curves, grid=grid, spec=resolved)
    return surface


def calibrate_bound_optionlets(*, curves: BoundOptionletCurves,
                              grid: NormalizedCapFloorGrid,
                              spec: ResolvedOptionletConventions,
                              collect_receipts: bool = False
                              ) -> tuple[OptionletSurface, tuple[HelperPremiumReceipt, ...]]:
    """Shared deterministic calibration after all quote and curve selection."""
    index_key = spec.index.upper()
    index_convention = resolve_index(index_key) if spec.rate_period == "1D" else resolve_index(
        index_key, tenor=spec.rate_period)
    index = make_index(index_key, tenor=None if index_convention.overnight else spec.rate_period,
                       forwarding_curve=curves.projection, override=curves.index_override)
    discount_curve = curves.stripping_discount
    calendar = _calendar(spec.calendar)
    convention = _convention(spec.business_day_convention)
    dc = _day_counter(spec.day_counter)
    expiries, strikes = grid.expiries, grid.strikes
    output_type, output_shift = spec.output_model, spec.output_displacement
    old_eval = ql.Settings.instance().evaluationDate
    old_mode = ql.IborCoupon.usingAtParCoupons()
    eval_date = _qldate(curves.asof)
    ql.Settings.instance().evaluationDate = eval_date
    (ql.IborCoupon.createAtParCoupons if spec.at_par_coupons else ql.IborCoupon.createIndexedCoupons)()
    try:
        node_reference=eval_date
        premiums = ()
        if spec.input_type == "OptionletVolatilities":
            # ORE's direct surface uses the configured settlement-date clock
            # for the underlying StrippedOptionlet's nodes, while the final
            # fixed adapter uses the as-of clock to query those times.
            if spec.source_direct_ore_compatibility:
                node_reference=calendar.advance(eval_date,spec.settlement_days,ql.Days)
            if index_convention.overnight:
                fixing_dates_qld=direct_overnight_fixing_dates(eval_date,index,expiries,
                    spec.rate_computation_period,spec.settlement_days,
                    require_future=not spec.source_direct_ore_compatibility)
            else:
                # ORE populateFixingDates uses the final coupon fixing on
                # the index's default MakeCapFloor schedule.
                if spec.source_direct_ore_compatibility:
                    fixing_dates_qld = tuple(max(eval_date+1, ql.as_floating_rate_coupon(
                        ql.MakeCapFloor(ql.CapFloor.Cap,_period(expiry),index,.04).floatingLeg()[-1]).fixingDate())
                        for expiry in expiries)
                else:
                    helpers=tuple(_native_helper(index,_period(e),strikes[0],eval_date,calendar)
                                  for e in expiries)
                    if any(not h.floatingLeg() for h in helpers):
                        raise UnsupportedInputError("native direct optionlet expiry has no future caplet")
                    fixing_dates_qld=tuple(ql.as_floating_rate_coupon(h.floatingLeg()[-1]).fixingDate()
                                           for h in helpers)
                    if any(fixing<=eval_date for fixing in fixing_dates_qld):
                        raise UnsupportedInputError("native direct optionlet fixing must be future")
            vol_rows = grid.volatilities
            adapter = _LinearOptionletAdapter(eval_date, dc, fixing_dates_qld, tuple(strikes),vol_rows,
                spec.time_interpolation == "LinearFlat", spec.strike_interpolation == "LinearFlat",node_reference)
        elif spec.interpolate_on == "TermVolatilities":
            cubic = strip_cubic_normal_optionlets(
                asof=eval_date, calendar=calendar, convention=convention, day_counter=dc,
                index=index, discount_curve=discount_curve, expiries=tuple(expiries),
                strikes=tuple(strikes), term_vols=grid.volatilities,
                at_par=spec.at_par_coupons)
            fixing_dates_qld, vol_rows, adapter = cubic.fixing_dates, cubic.vols, cubic
            if collect_receipts:
                helper_fixings = {expiry: tuple(_pydate(ql.as_floating_rate_coupon(cf).fixingDate())
                    for cf in _native_helper(index, _period(expiry), strikes[0], eval_date, calendar).floatingLeg())
                    for expiry in expiries}
                premiums = tuple(HelperPremiumReceipt(expiry,strike,helper_fixings[expiry],target,actual)
                                  for expiry,strike,target,actual in cubic.quote_residuals)
        else:
            fixing_dates_qld, vol_rows, premiums = _strip_native_linear(
                index=index, grid=grid, asof=eval_date, calendar=calendar,
                day_counter=dc, discount_curve=discount_curve,
                input_volatility_type=spec.input_model, input_shift=spec.input_displacement,
                output_volatility_type=output_type, output_shift=output_shift,
                collect_receipts=collect_receipts)
            adapter = _LinearOptionletAdapter(eval_date, dc, fixing_dates_qld, tuple(strikes), vol_rows,
                spec.time_interpolation == "LinearFlat", spec.strike_interpolation == "LinearFlat")
        fixing_dates = tuple(_pydate(d) for d in fixing_dates_qld)
        fixing_times = tuple(float(dc.yearFraction(node_reference, d)) for d in fixing_dates_qld)
        strike_rows = tuple(tuple(strikes) for _ in fixing_dates)
        term_expiry_dates = (fixing_dates if spec.input_type == "OptionletVolatilities" else
            tuple(_pydate(calendar.advance(eval_date, _period(e), convention)) for e in expiries))
        term_quote_ids = tuple(tuple(zip(strikes, row)) for row in grid.quote_ids)
        source_rows = tuple(tuple(
            min(term_quote_ids[min(range(len(term_expiry_dates)), key=lambda j: abs((term_expiry_dates[j] - fixing).days))],
                key=lambda pair: abs(pair[0] - strike))[1]
            for strike in strike_row
        ) for fixing, strike_row in zip(fixing_dates, strike_rows))
        provenance = ";".join([qid for row in term_quote_ids for _, qid in row] + list(spec.calibration_quote_ids))
        output_kwargs = {} if output_type == "Normal" else {
            "volatility_type": output_type, "displacement": output_shift}
        surface_type = NormalOptionletSurface if output_type == "Normal" else OptionletSurface
        surface = surface_type(index_key, fixing_dates, fixing_times, strike_rows, vol_rows,
            source_rows, term_expiry_dates, term_quote_ids, provenance, adapter, spec.day_counter,
            allow_extrapolation=spec.allow_extrapolation, calibration_quote_ids=spec.calibration_quote_ids,
            **output_kwargs)
        return surface, premiums
    finally:
        ql.Settings.instance().evaluationDate = old_eval
        (ql.IborCoupon.createAtParCoupons if old_mode else ql.IborCoupon.createIndexedCoupons)()


def strip_normal_optionlets(snapshot: object, built_market: object, spec: CapFloorCalibrationSpec) -> CapFloorMarket:
    """Resolve a specifically normal output surface for normal-only consumers."""
    if spec.effective_volatility_type != "Normal":
        raise UnsupportedInputError("normal-only optionlet consumer cannot receive non-normal output")
    return build_optionlet_market(snapshot,built_market,spec)
