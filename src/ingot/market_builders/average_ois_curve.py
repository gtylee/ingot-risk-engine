"""Bootstrap terminal native Average OIS composite helpers with distinct roles."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import exp, fsum, isfinite, log

import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _date, _day_counter
from ingot.market_builders.average_ois_geometry import resolve_average_ois_geometry
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.helper_pillars import segment_policy
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflow, RateHelperCashflowGroup


@dataclass(frozen=True, slots=True)
class AverageOisCurveClosure:
    curve: ql.YieldTermStructure
    pillars: tuple[HelperPillar,...]
    cashflows: tuple[RateHelperCashflowGroup,...]


def conventional_prefix(spec):
    """A sequential terminal strip must follow all supported standard helpers."""
    prefix=[]
    reached_average=False
    for segment in spec.helper_segments:
        policy = segment_policy(segment)
        if policy.priority != 0 or policy.min_distance != 1 or policy.duplicate_pillar_policy != "KeepLast":
            raise UnsupportedInputError("Average OIS terminal strip does not support nondefault prefix/overlap policy")
        if segment.segment_type=="Average OIS":
            reached_average=True
        elif reached_average:
            raise UnsupportedInputError("Average OIS scalar bootstrap requires terminal composite segments")
        else:
            if policy.pillar_choice!="LastRelevantDate":
                raise UnsupportedInputError("Average OIS prefix requires full last-relevant standard helper pillars")
            prefix.append(segment)
    if not reached_average:
        raise ValueError("selected curve does not contain Average OIS")
    if not prefix:
        return None
    ids={key for segment in prefix for key in segment.quote_ids}
    return replace(spec,helper_segments=tuple(prefix),
                   quote_specs=tuple(quote for quote in spec.quote_specs if quote.quote_id in ids))


def _economics(geometry, projection, discount, fixed_rate, spread):
    fixed_annuity=fsum(row.accrual_fraction*discount.discount(_date(row.payment_date)) for row in geometry.fixed)
    spread_annuity=fsum(row.accrual_fraction*discount.discount(_date(row.payment_date)) for row in geometry.spread)
    overnight_pv=fsum(row.forecast_rate(projection)*row.accrual_fraction*
                      discount.discount(_date(row.payment_date)) for row in geometry.overnight)
    if fixed_annuity<=0. or spread_annuity<=0.:
        raise ArithmeticError("Average OIS annuities must be positive")
    implied_rate=(overnight_pv+spread*spread_annuity)/fixed_annuity
    implied_spread=(fixed_rate*fixed_annuity-overnight_pv)/spread_annuity
    if not all(isfinite(value) for value in (implied_rate,implied_spread)):
        raise ArithmeticError("Average OIS implied quote is nonfinite")
    return implied_rate,implied_spread


def _cashflows(spec, composite, geometry, projection, discount, fixed_rate, spread):
    rows=[]
    for leg_no,coupons,sign,rate in ((0,geometry.fixed,1.,fixed_rate),
                                   (1,geometry.overnight,-1.,None),
                                   (2,geometry.spread,-1.,spread)):
        for number,row in enumerate(coupons,1):
            discount_factor=discount.discount(_date(row.payment_date))
            coupon_rate=row.forecast_rate(projection) if rate is None else rate
            fixing=row.native_report_fixing_date if rate is None else None
            rows.append(RateHelperCashflow(
                leg_no,number,row.payment_date,spec.currency,
                sign*1e6*row.accrual_fraction*coupon_rate,discount_factor,
                "InterestProjected" if rate is None else "Interest",
                coupon_rate,row.accrual_fraction,row.accrual_start,row.accrual_end,
                0.,fixing,coupon_rate if rate is None else None,1e6,
            ))
    return RateHelperCashflowGroup(
        spec.curve_id,"Average OIS",spec.currency,((spec.currency,1.),),
        composite.spread_quote_id,geometry.pillar,tuple(rows),
    )


def build_average_ois_curve(asof,spec,quote_values,dependency_curves,*,prefix_curve=None,
                            prefix_pillars=(),prefix_cashflows=(),capture_cashflows=False):
    """Calibrate native Takada average coupons, not QL arithmetic lockout.

    A custom terminal scalar bootstrap is necessary because QL-Python's
    simple-averaged OIS helper forbids lockout, and cannot preserve native
    QuantExt's separate fixed/ON payment geometry or composite quote formula.
    """
    if (spec.interpolation_method.strip().casefold()!="loglinear"
            or spec.interpolation_variable.strip().casefold()!="discount"
            or spec.extrapolation_method!="ContinuousForward"):
        raise UnsupportedInputError("Average OIS requires source log-linear discount interpolation")
    prefix=conventional_prefix(spec)
    if bool(prefix) != (prefix_curve is not None):
        raise ValueError("Average OIS requires its complete conventional prefix curve")
    discount_id=spec.discount_curve_id or spec.curve_id
    external=discount_id!=spec.curve_id
    discount=dependency_curves.get(discount_id) if external else None
    if external and (not isinstance(discount,ql.YieldTermStructure) or discount.referenceDate()!=_date(asof)):
        raise UnsupportedInputError("Average OIS requires the selected external discount curve on the same as-of")
    if set(dependency_curves)-({discount_id} if external else set()):
        raise UnsupportedInputError("Average OIS received unselected dependency curves")

    day_counter=_day_counter(spec.day_counter)
    if prefix_curve is None:
        dates,discounts=[asof],[1.]
    else:
        dates=[day.to_date() for day in prefix_curve.dates()]
        discounts=[float(value) for value in prefix_curve.data()]

    selected=[]
    for segment in spec.helper_segments:
        if segment.segment_type!="Average OIS":
            continue
        if segment.projection_curve not in {None,"",spec.curve_id}:
            raise UnsupportedInputError("Average OIS external projection solve-for-discount is outside this terminal lane")
        for composite in segment.average_ois_quotes:
            try:
                rate=float(quote_values[composite.rate_quote_id])
                spread=float(quote_values[composite.spread_quote_id])
            except KeyError as exc:
                raise UnsupportedInputError("Average OIS requires both source quote components") from exc
            if not isfinite(rate) or not isfinite(spread):
                raise UnsupportedInputError("Average OIS quote components must be finite")
            geometry=resolve_average_ois_geometry(asof,segment.average_ois,composite.tenor,
                spec.currency,segment.pillar_choice)
            selected.append((geometry,composite,rate,spread))
    selected.sort(key=lambda row:row[0].pillar)
    if not selected:
        raise UnsupportedInputError("Average OIS has no composite helpers")
    for geometry,composite,rate,spread in selected:
        if geometry.pillar<=dates[-1]:
            raise UnsupportedInputError("Average OIS requires strictly increasing terminal composite pillars")
        elapsed=day_counter.yearFraction(_date(dates[-1]),_date(geometry.pillar))
        prev_log=log(discounts[-1])

        def candidate(node_log):
            return DiscountCurveNodes(tuple((*dates,geometry.pillar)),
                tuple((*discounts,exp(node_log)))).to_quantlib(day_counter,extrapolate=False)

        def objective(node_log):
            trial=candidate(node_log)
            implied,_=_economics(geometry,trial,discount if external else trial,rate,spread)
            return implied-rate

        # Solve one positive discount node on the complete preceding curve.
        # Bounded log-discount space permits negative as well as positive rates.
        for bound in (.25,1.,4.,12.):
            a,b=prev_log-bound*elapsed,prev_log+bound*elapsed
            left,right=objective(a),objective(b)
            if left*right<=0.:
                solver=ql.Brent()
                solver.setMaxEvaluations(100)
                root=float(solver.solve(objective,1e-13,prev_log,a,b))
                break
        else:
            raise ArithmeticError(f"Average OIS root not bracketed for {composite.spread_quote_id}")
        dates.append(geometry.pillar);discounts.append(exp(root))

    final=DiscountCurveNodes(tuple(dates),tuple(discounts)).to_quantlib(
        day_counter,extrapolate=spec.extrapolate)
    report_discount=discount if external else final
    pillars,flows=list(prefix_pillars),list(prefix_cashflows)
    for geometry,composite,rate,spread in selected:
        implied_rate,implied_spread=_economics(geometry,final,report_discount,rate,spread)
        if max(abs(implied_rate-rate),abs(implied_spread-spread))>1e-9:
            raise ArithmeticError("Average OIS composite failed independent rate/spread repricing")
        # Native report label and market quote are the basis spread.  Implied
        # spread is the economically equivalent quote with fixed rate held.
        pillars.append(HelperPillar(
            composite.spread_quote_id,spread,geometry.pillar,implied_spread,implied_spread-spread,
            ((composite.rate_quote_id,rate),(composite.spread_quote_id,spread)),
            composite.rate_quote_id,rate,implied_rate,
        ))
        if capture_cashflows:
            flows.append(_cashflows(spec,composite,geometry,final,report_discount,rate,spread))
    return AverageOisCurveClosure(final,tuple(pillars),tuple(flows))
