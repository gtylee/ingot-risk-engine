"""Source normal optionlet surfaces: direct quotes or calibrated term-vol helpers."""
from __future__ import annotations
from math import sqrt
import QuantLib as ql
from .helpers import _native_helper
from .cubic_stripping import strip_cubic_normal_optionlets
from ingot.errors import UnsupportedInputError
from ingot.conventions.indices import make_index, resolve_index
from .conventions import _calendar, _convention, _day_counter, _period, _qldate, _pydate
from .quotes import CapFloorCalibrationSpec, _quote_rows, source_shift_quote
from .surface import CapFloorMarket, NormalOptionletSurface, OptionletSurface, _LinearOptionletAdapter
from .overnight import direct_overnight_fixing_dates


def _strip_native_linear(index: ql.IborIndex, expiries: list[str],
                         points: dict[str, dict[float, tuple[float, str]]],
                         strikes: list[float], asof: ql.Date,
                         calendar: ql.Calendar, day_counter: ql.DayCounter,
                         discount_curve: ql.YieldTermStructure, *, input_volatility_type="Normal",
                         input_shift=0.0, output_volatility_type="Normal", output_shift=0.0) -> tuple[tuple[ql.Date, ...], tuple[tuple[float, ...], ...]]:
    """Recover optionlet vols from configured term-vol helper prices.

    For each expiry/strike the configured term quote is repriced on the helper
    schedule with a flat normal volatility. Bisection then finds a terminal
    optionlet volatility whose cumulative helper price matches that target;
    the bootstrapped surface is checked by repricing the same helper. The
    helper intentionally uses the index value date and excludes its first
    caplet, matching the implemented ORE helper convention.
    """
    discount_handle = ql.YieldTermStructureHandle(discount_curve)
    pillar_dates: list[ql.Date] = []
    pillar_rows: list[list[float]] = [[] for _ in strikes]
    sample_dates: list[ql.Date] = []
    for expiry in expiries:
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
            quote_vol = points[expiry][strike][0]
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
            residual = abs(candidate(stripped) - target)
            if residual > max(1.0e-8, abs(target) * 1.0e-10):
                raise UnsupportedInputError(
                    f"native cap/floor quote did not reprice at {expiry} strike {strike:g}: {residual:g}"
                )
            pillar_rows[j].append(stripped)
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
    return ordered_samples, tuple(sample_rows)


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
        discount_curve = built_market.discount_curves[index_convention.currency]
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
    calendar, convention, dc = _calendar(spec.calendar), _convention(spec.business_day_convention), _day_counter(spec.day_counter)
    index = make_index(index_key, tenor=None if index_convention.overnight else spec.rate_period, forwarding_curve=forward_curve,
                       override=getattr(built_market, "index_overrides", {}).get(index_key))
    expiries, points = _quote_rows(snapshot, spec)
    strikes = sorted({k for row in points.values() for k in row})
    for i, expiry in enumerate(expiries):
        row = points[expiry]
        if set(row) != set(strikes):
            raise UnsupportedInputError("cap/floor term-vol grid must be rectangular; missing strike quotes are not filled")
    shift, shift_key = source_shift_quote(snapshot, spec)
    output_type = spec.effective_volatility_type
    # ORE maps both lognormal labels onto QuantLib's ShiftedLognormal; absent
    # an explicit output shift, the input displacement is retained.
    output_shift = shift if output_type != "Normal" else 0.
    if output_type != "Normal":
        output_type = "ShiftedLognormal" if output_shift > 0 else "Lognormal"
    old_eval = ql.Settings.instance().evaluationDate
    old_mode = ql.IborCoupon.usingAtParCoupons()
    eval_date = _qldate(snapshot.asof)
    ql.Settings.instance().evaluationDate = eval_date
    (ql.IborCoupon.createAtParCoupons if spec.at_par_coupons else ql.IborCoupon.createIndexedCoupons)()
    try:
        node_reference=eval_date
        if spec.input_type == "OptionletVolatilities":
            # ORE's direct surface uses the configured settlement-date clock
            # for the underlying StrippedOptionlet's nodes, while the final
            # fixed adapter uses the as-of clock to query those times.
            node_reference=calendar.advance(eval_date,spec.settlement_days,ql.Days)
            if index_convention.overnight:
                fixing_dates_qld=direct_overnight_fixing_dates(eval_date,index,expiries,
                    spec.rate_computation_period,spec.settlement_days)
            else:
                # ORE populateFixingDates uses the final coupon fixing on
                # the index's default MakeCapFloor schedule.
                fixing_dates_qld = tuple(max(eval_date+1,
                    ql.as_floating_rate_coupon(ql.MakeCapFloor(ql.CapFloor.Cap, _period(expiry), index, .04).floatingLeg()[-1]).fixingDate())
                    for expiry in expiries)
            vol_rows = tuple(tuple(points[e][k][0] for k in strikes) for e in expiries)
            adapter = _LinearOptionletAdapter(eval_date, dc, fixing_dates_qld, tuple(strikes),vol_rows,
                spec.time_interpolation == "LinearFlat", spec.strike_interpolation == "LinearFlat",node_reference)
        elif spec.interpolate_on == "TermVolatilities":
            grid = strip_cubic_normal_optionlets(
                asof=eval_date, calendar=calendar, convention=convention, day_counter=dc,
                index=index, discount_curve=discount_curve, expiries=tuple(expiries),
                strikes=tuple(strikes), term_vols=tuple(tuple(points[e][k][0] for k in strikes) for e in expiries),
                at_par=spec.at_par_coupons)
            fixing_dates_qld, vol_rows, adapter = grid.fixing_dates, grid.vols, grid
        else:
            fixing_dates_qld, vol_rows = _strip_native_linear(index, expiries, points, strikes,
                                                              eval_date, calendar, dc, discount_curve,
                                                              input_volatility_type=spec.volatility_type, input_shift=shift,
                                                              output_volatility_type=output_type, output_shift=output_shift)
            adapter = _LinearOptionletAdapter(eval_date, dc, fixing_dates_qld, tuple(strikes), vol_rows,
                spec.time_interpolation == "LinearFlat", spec.strike_interpolation == "LinearFlat")
        fixing_dates = tuple(_pydate(d) for d in fixing_dates_qld)
        fixing_times = tuple(float(dc.yearFraction(node_reference, d)) for d in fixing_dates_qld)
        strike_rows = tuple(tuple(strikes) for _ in fixing_dates)
        term_expiry_dates = (fixing_dates if spec.input_type == "OptionletVolatilities" else
            tuple(_pydate(calendar.advance(eval_date, _period(e), convention)) for e in expiries))
        term_quote_ids = tuple(tuple(sorted((strike, qid) for strike, (vol, qid) in points[e].items())) for e in expiries)
        source_rows = tuple(tuple(
            min(term_quote_ids[min(range(len(term_expiry_dates)), key=lambda j: abs((term_expiry_dates[j] - fixing).days))],
                key=lambda pair: abs(pair[0] - strike))[1]
            for strike in strike_row
        ) for fixing, strike_row in zip(fixing_dates, strike_rows))
        provenance = ";".join([qid for row in term_quote_ids for _, qid in row] + ([shift_key] if shift_key else []))
        output_kwargs = {} if output_type == "Normal" else {
            "volatility_type": output_type, "displacement": output_shift}
        surface_type = NormalOptionletSurface if output_type == "Normal" else OptionletSurface
        surface = surface_type(index_key, fixing_dates, fixing_times, strike_rows, vol_rows,
            source_rows, term_expiry_dates, term_quote_ids, provenance, adapter, spec.day_counter,
            allow_extrapolation=spec.allow_extrapolation, calibration_quote_ids=(shift_key,) if shift_key else (),
            **output_kwargs)
        return CapFloorMarket({index_key: surface}, {index_key: provenance})
    finally:
        ql.Settings.instance().evaluationDate = old_eval
        (ql.IborCoupon.createAtParCoupons if old_mode else ql.IborCoupon.createIndexedCoupons)()


def strip_normal_optionlets(snapshot: object, built_market: object, spec: CapFloorCalibrationSpec) -> CapFloorMarket:
    """Resolve a specifically normal output surface for normal-only consumers."""
    if spec.effective_volatility_type != "Normal":
        raise UnsupportedInputError("normal-only optionlet consumer cannot receive non-normal output")
    return build_optionlet_market(snapshot,built_market,spec)
