"""Caller-resolved local calibration quote adjoints of native model-XVA risk.

The quote basket is explicit and already calibrated. Its market-volatility
axis is distinct from the physical model axis. One basket's parameters are
allowed to recalibrate, holding all other model parameters and pricing curves,
credit and native CRNs fixed. This is not an ORE XML raw-market adapter or a
joint calibration cascade.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from ingot.aad_model_xva import PreparedCrossAssetModelXva,CrossAssetModelXvaAadResult
from ingot.conventions.daycounts import year_fraction
from ingot.domain.risk_objective import RiskObjective
from ingot.numerical.fx_calibration_aad import FxSigmaCalibrationAdjoint
from ingot.numerical.lgm_calibration_aad import LgmNormalVolCalibrationAdjoint
from ingot.scenario_identity import canonical_day_counter


@dataclass(frozen=True,slots=True)
class ModelCalibrationQuoteRisk:
    """One scalar XVA objective's local re-calibrated raw-volatility gradient."""
    objective: RiskObjective
    objective_value: float
    quote_kind: str
    quote_ids: tuple[str,...]
    quote_values: tuple[float,...]
    values: tuple[float,...]
    physical_model_identity: str
    crn_identity: str
    source_plan_identity: str
    calibration_identity: str
    condition_number: float
    solve_residual: float
    source_scope: str="caller_resolved_local_calibration_basket"
    held_fixed: str="other_model_parameters_pricing_curves_credit_crn"

    def __post_init__(self):
        if (not isinstance(self.objective,RiskObjective) or self.objective.market_treatment!="recalibrated_market" or self.objective.derivative_method!="implicit"
                or self.quote_kind not in {"normal_volatility","black_volatility"}
                or not self.quote_ids or len(self.quote_ids)!=len(set(self.quote_ids))
                or len(self.quote_ids)!=len(self.quote_values) or len(self.quote_ids)!=len(self.values)
                or any(not isfinite(x) or x<=0 for x in self.quote_values)
                or not all(isfinite(x) for x in (*self.values,self.objective_value,self.condition_number,self.solve_residual))):
            raise ValueError("quote risk requires a finite ordered local calibration receipt")

    @property
    def per_vol_bp(self):
        """Change for a 1e-4 absolute implied-volatility increment."""
        return tuple(value*1e-4 for value in self.values)


def _source_gradient(plan,result,objective):
    if not isinstance(plan,PreparedCrossAssetModelXva) or not isinstance(result,CrossAssetModelXvaAadResult):
        raise TypeError("prepared model XVA plan and completed physical model adjoint required")
    plan.validate_source()
    graph=plan.model_paths.graph
    if (result.plan_identity!=plan.identity or result.scenario_identity!=plan.scenario_identity
            or result.crn_identity!=plan.model_paths.crn_identity or result.model_identity!=graph.identity
            or result.parameter_values!=graph.values or result.path_ids!=plan.path_ids or result.dates!=plan.dates):
        raise ValueError("physical model gradient does not belong to this exact native XVA plan")
    if objective not in {"npv","cva","dva"}:
        raise ValueError("quote projection objective must be npv, cva, or dva")
    gradient=getattr(result,f"{objective}_gradient")
    if gradient.parameter_keys!=graph.keys or gradient.model_identity!=graph.identity:
        raise ValueError("physical model gradient axis differs from the exact source model")
    return gradient,float(getattr(result,objective))


def _result(plan,gradient,value,projection,quote_kind,quote_ids,quote_values):
    old=gradient.objective
    objective=RiskObjective(old.name,old.value_unit,old.measure,"recalibrated_market","implicit",old.value_currency)
    return ModelCalibrationQuoteRisk(objective,value,quote_kind,quote_ids,quote_values,projection.quote_gradient,
        gradient.model_identity,plan.model_paths.crn_identity,plan.identity,projection.quote_identity,
        projection.condition_number,projection.solve_residual)


def project_fx_model_xva_quotes(plan,result,adjoint:FxSigmaCalibrationAdjoint,*,objective="cva") -> ModelCalibrationQuoteRisk:
    """Project one actual XVA model cotangent through a local caller FX basket.

    Each Black target's strike, source helper/forward discounts and clock are
    already resolved by the caller. The receipt proves the exact model axis,
    not the provenance of an unspecified ORE raw quote/helper adapter.
    """
    gradient,value=_source_gradient(plan,result,objective)
    graph=plan.model_paths.graph
    if (not isinstance(adjoint,FxSigmaCalibrationAdjoint) or adjoint.model.identity!=graph.identity
            or adjoint.model.keys!=graph.keys or adjoint.model.values!=graph.values):
        raise ValueError("FX calibration adjoint does not belong to the exact physical model axis")
    # Require the exact source model helper geometry at an explicit date.
    # The caller's market target helper clock may differ from the model clock.
    # Do not infer the date from an unlabelled floating-point expiry.
    spec=graph.spec
    dom=spec.domestic_currency
    factor=next(f for f in spec.fx_factors if f.pair==adjoint.quotes[0].pair)
    spot=next(q.rate for q in plan.request.spots if (q.base_currency,q.quote_currency)==(factor.base_currency,factor.quote_currency))
    curve_dom=plan.source.discount_curves[dom].curve
    curve_for=plan.source.discount_curves[factor.base_currency].curve
    model_clocks={spec.process_clock,dict(spec.rate_params)[dom].model_day_counter}
    clocks={canonical_day_counter(clock) for clock in model_clocks}
    for quote in adjoint.quotes:
        if (quote.expiry_date is None or quote.expiry_date<=plan.request.context.asof
                or quote.model_time_clock not in clocks):
            raise ValueError("XVA FX quote projection requires an explicitly dated source model helper clock")
        expiry=year_fraction(quote.model_time_clock,plan.request.context.asof,quote.expiry_date)
        discount=curve_dom.discount_at_date(quote.expiry_date)
        forward=spot*curve_for.discount_at_date(quote.expiry_date)/discount
        if not np.allclose((expiry,discount,forward),(quote.model_expiry,quote.model_discount,quote.model_forward),
                          rtol=1e-13,atol=1e-13):
            raise ValueError("FX calibration helper geometry differs from the native dated source")
    projection=adjoint.project(gradient.values)
    return _result(plan,gradient,value,projection,"black_volatility",
                   tuple(q.quote_id for q in adjoint.quotes),tuple(q.volatility for q in adjoint.quotes))


def _validate_dated_curve(raw,curve):
    """Bind a caller's calibration curve to the actual native dated source.

    Both explicit source nodes and the source day count/clock/interpolation
    must agree. Extra hidden nodes or unobserved interpolation are rejected.
    """
    clock=canonical_day_counter(raw.day_count)
    expected=tuple((0. if day==raw.knots[0][0] else year_fraction(clock,raw.knots[0][0],day),df) for day,df in raw.knots)
    actual=tuple(getattr(curve,"interpolation_knots",()))
    if (curve.reference_date!=raw.knots[0][0] or canonical_day_counter(curve.day_counter)!=clock
            or curve.interpolation!=raw.interpolation
            or curve.extrapolation_policy!=("flat_forward" if raw.extrapolate else "bounded")
            or len(actual)!=len(expected) or not np.allclose(actual,expected,rtol=1e-13,atol=1e-13)
            or not np.allclose(tuple(curve.discount_date(day) for day,_ in raw.knots),
                              tuple(df for _,df in raw.knots),rtol=1e-13,atol=1e-13)):
        raise ValueError("LGM calibration curve does not match the native dated curve source")


def project_lgm_model_xva_quotes(plan,result,adjoint:LgmNormalVolCalibrationAdjoint,*,objective="cva") -> ModelCalibrationQuoteRisk:
    """Project local alpha risk through a verified fitted normal-vol basket.

    Native source linking for ORE file calibration is deliberately absent;
    the caller supplies the fit and its exact raw dated curve recipe. Other
    model factors, including all FX sigma buckets, remain fixed.
    """
    gradient,value=_source_gradient(plan,result,objective)
    if not isinstance(adjoint,LgmNormalVolCalibrationAdjoint):
        raise TypeError("resolved LGM normal-vol calibration adjoint required")
    adjoint.validate_source()
    fit=adjoint.calibration
    currencies={inst.convention.profile.currency for inst in fit.instruments}
    graph=plan.model_paths.graph
    if len(currencies)!=1:
        raise ValueError("one configured currency's LGM calibration basket required")
    currency=next(iter(currencies))
    if currency not in graph.spec.currencies:
        raise ValueError("LGM calibration currency does not appear on the physical model axis")
    i=graph.spec.currencies.index(currency)
    params=graph.spec.rate_params[i][1]
    if (params.alpha_times!=fit.alpha_times or params.alpha_values!=fit.alpha_values
            or params.kappa_times or params.kappa_values!=(fit.kappa,) or params.shift!=0. or params.scaling!=1.
            or params.model_reference_date!=fit.model_reference_date or params.model_day_counter!=fit.model_day_counter):
        raise ValueError("LGM calibration fitted alpha schedule differs from the physical model axis")
    request=plan.request
    raw_curves={curve.curve_id:curve for curve in request.market.curves}
    raw=raw_curves[request.market_configuration.discount_curves[currency]]
    _validate_dated_curve(raw,adjoint.curve)
    source_discount=plan.source.discount_curves[currency].curve
    for inst in fit.instruments:
        # Exact date discount geometry must match too: a mutable callable can
        # preserve all named knots but change interpolated calibration dates.
        if not np.allclose(tuple(source_discount.discount_at_date(day) for day in inst.curve_dates),
                           inst.curve_discounts,rtol=1e-13,atol=1e-13):
            raise ValueError("LGM calibration discount geometry differs from native source")
        if inst.projection_curve_digest is None:
            continue
        index=inst.convention.profile.floating_index_name
        reference=request.market_configuration.projection_curves.get(index)
        if reference is None or reference not in raw_curves:
            raise ValueError("LGM calibration projection role is absent from the native source")
        projection=(adjoint.projection_curve if adjoint.projection_curves is None
                    else adjoint.projection_curves.get(inst.projection_curve_digest))
        _validate_dated_curve(raw_curves[reference],projection)
        if index in plan.source.projection_curves and not np.allclose(
                tuple(plan.source.projection_curves[index].curve.discount_at_date(day) for day in inst.curve_dates),
                inst.projection_discounts,rtol=1e-13,atol=1e-13):
            raise ValueError("LGM calibration projection geometry differs from native source")
    positions=range(graph.rate_alpha[i].start,graph.rate_alpha[i].stop)
    projection=adjoint.project(tuple(gradient.values[pos] for pos in positions))
    return _result(plan,gradient,value,projection,"normal_volatility",
        tuple(inst.quote.quote_id for inst in fit.instruments),tuple(inst.quote.normal_volatility for inst in fit.instruments))


__all__=["ModelCalibrationQuoteRisk","project_fx_model_xva_quotes","project_lgm_model_xva_quotes"]
