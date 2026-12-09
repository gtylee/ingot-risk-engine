"""Implicit raw normal-vol quote risk through the resolved LGM swaption basket.

The calibration has a fixed kappa, immutable contractual schedules and curve
handles. It is differentiated at its verified fitted alpha schedule. The
exercise integration boundary is fixed at the base root: the boundary term
vanishes because the option payoff is exactly zero there. No numerical
recalibration is performed in the adjoint.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite, pi, sqrt
from typing import Mapping

import numpy as np

from ingot.calibration.lgm.pricing import _prepare_pricing_context, _validate_curve
from ingot.calibration.lgm.swaption import source_curve_digest
from ingot.calibration.lgm.types import CalibrationResult
from ingot.numerical.model_risk_aad import project_calibration_quote_adjoint
from ingot.numerical.backend import NumericalBackend
from ingot.products.normal_option import bachelier_graph_value
from ingot.simulation.lgm import LGM1F,LGMParams


def _variance(time,knots,alpha):
    import torch
    edges=(0.,*knots)
    widths=tuple(max(0.,min(time,edges[i+1] if i+1<len(edges) else time)-left)
                 for i,left in enumerate(edges))
    return torch.dot(alpha.square(),torch.tensor(widths,dtype=alpha.dtype))


def _bachelier(inst,volatility):
    std=volatility*sqrt(inst.quote_expiry_time)
    if float(std.detach())<=1e-14:
        raise ValueError("normal quote AAD requires positive interior volatility")
    ops=NumericalBackend.torch()
    return inst.annuity*bachelier_graph_value(ops.array(inst.forward),ops.array(inst.quote.strike),
                                            std,inst.quote.payer,ops=ops)


def _swaption_price(inst,context,params,alpha,order):
    import torch
    t=inst.expiry_time
    zeta=_variance(t,params.alpha_times,alpha)
    if float(zeta.detach())<=1e-24:
        raise ValueError("LGM calibration AAD requires positive expiry variance")
    h_t=LGM1F(params).H(t)
    convexities=[]
    for terms in context.floating_payments:
        if terms.fixing_time<t-1e-14:
            raise ValueError("floating fixing precedes swaption exercise")
        variance=_variance(terms.fixing_time,params.alpha_times,alpha)-zeta
        if float(variance.detach())<-1e-14:
            raise ValueError("invalid fixing variance")
        convexities.append(torch.exp((terms.maturity.loading-terms.value.loading)*
                                    (terms.maturity.loading-terms.payment.loading)*variance))

    def signed_z(z):
        x=torch.sqrt(zeta)*z
        def bond(node):
            h=node.loading
            return node.discount_ratio*torch.exp(-(h-h_t)*x-.5*(h*h-h_t*h_t)*zeta)
        annuity=sum(terms.accrual*bond(terms.bond) for terms in context.fixed_payments)
        floating=sum(((terms.projection_ratio*convexity*bond(terms.value)/bond(terms.maturity)-1.)
                    /terms.accrual+terms.coupon.spread)*terms.coupon.coupon_accrual*bond(terms.payment)
                    for terms,convexity in zip(context.floating_payments,convexities,strict=True))
        return floating-inst.quote.strike*annuity

    def detached(value):
        with torch.no_grad():
            return float(signed_z(torch.tensor(value,dtype=alpha.dtype)))

    # Establish a unique continuous exercise crossing. The native pricer's
    # root uses the same signed payoff and [-10,10] normal-coordinate bracket.
    grid=np.linspace(-10.,10.,65)
    signs=np.asarray([detached(value) for value in grid])
    transitions=sum((signs[:-1]>0)!=(signs[1:]>0))
    if not np.isfinite(signs).all() or transitions>1:
        raise ValueError("unsupported non-monotone exercise region for model calibration AAD")
    segments=((-10.,10.),)
    if transitions:
        left,right=-10.,10.
        base_positive=signs[0]>0
        for _ in range(100):
            middle=(left+right)*.5
            if (detached(middle)>0)==base_positive: left=middle
            else: right=middle
        boundary=(left+right)*.5
        if abs(detached(boundary))>1e-10:
            raise ValueError("exercise boundary did not resolve to a zero payoff")
        segments=((-10.,boundary),(boundary,10.))
    nodes,weights=np.polynomial.legendre.leggauss(order)
    result=alpha.sum()*0.
    for left,right in segments:
        if right-left<=1e-14: continue
        z=torch.tensor((left+right)/2+(right-left)*nodes/2,dtype=alpha.dtype)
        w=torch.tensor((right-left)*weights/2,dtype=alpha.dtype)
        x=torch.sqrt(zeta)*z
        payoff=torch.relu(signed_z(z) if inst.quote.payer else -signed_z(z))
        result=result+torch.dot(w,payoff*context.expiry_discount*torch.exp(
            -h_t*x-.5*h_t*h_t*zeta-.5*z.square())/sqrt(2*pi))
    return result


@dataclass(frozen=True,slots=True)
class LgmNormalVolCalibrationAdjoint:
    """Source-provenance checked, fixed-kappa normal-volatility quote adjoint."""
    calibration: CalibrationResult
    curve: object
    projection_curve: object|None=None
    projection_curves: Mapping[str,object]|None=None
    quadrature_order: int=320
    alpha_jacobian: tuple[tuple[float,...],...]=field(init=False)
    quote_jacobian: tuple[tuple[float,...],...]=field(init=False)
    residuals: tuple[float,...]=field(init=False)
    condition_number: float=field(init=False)
    identity: str=field(init=False)

    def __post_init__(self):
        import torch
        fit=self.calibration
        if (not isinstance(fit,CalibrationResult) or not fit.success
                or len(fit.alpha_values)!=len(fit.instruments)
                or any(value<=0 for value in fit.alpha_values)
                or self.quadrature_order<64 or self.projection_curve is not None and self.projection_curves is not None
                or source_curve_digest(self.curve)!=fit.source_curve_digest):
            raise ValueError("verified interior native calibration and matching curves required")
        params=LGMParams(fit.alpha_times,fit.alpha_values,(),(fit.kappa,),
            model_reference_date=fit.model_reference_date,model_day_counter=fit.model_day_counter,
            provenance="manual-calibration-adjoint")
        alpha=torch.tensor(fit.alpha_values,dtype=torch.float64,requires_grad=True)
        quotes=torch.tensor(tuple(inst.quote.normal_volatility for inst in fit.instruments),
                            dtype=torch.float64,requires_grad=True)
        residuals,prices=[],[]
        for i,inst in enumerate(fit.instruments):
            projection=self.projection_curve if self.projection_curves is None else self.projection_curves.get(inst.projection_curve_digest)
            _validate_curve(inst,self.curve,projection)
            context=_prepare_pricing_context(inst,fit.model_reference_date,self.curve,fit.kappa,projection)
            model=_swaption_price(inst,context,params,alpha,self.quadrature_order)
            target=_bachelier(inst,quotes[i])
            residuals.append(model-target); prices.append(float(model.detach()))
            if abs(float(target.detach())-inst.target_price)>1e-11:
                raise ValueError("actual raw normal-vol target did not reprice")
        residual=torch.stack(residuals)
        actual=residual.detach().numpy()
        if (not np.allclose(prices,fit.model_prices,atol=1e-9,rtol=1e-10)
                or np.max(np.abs(actual))>1e-8):
            raise ValueError("LGM residuals do not reproduce the existing calibrated market")
        fz,fq=[],[]
        for i in range(len(fit.instruments)):
            gz,gq=torch.autograd.grad(residual[i],(alpha,quotes),retain_graph=i+1<len(fit.instruments))
            fz.append(gz.detach().numpy()); fq.append(gq.detach().numpy())
        fz,fq=np.asarray(fz),np.asarray(fq)
        if np.any(np.diag(fq)>=-1e-12) or np.any(fq-np.diag(np.diag(fq))):
            raise ValueError("normal quote residual has vanishing vega or mixed source identities")
        result=project_calibration_quote_adjoint(np.zeros(len(fit.alpha_values)),fz,fq)
        def immutable(matrix): return tuple(tuple(float(x) for x in row) for row in matrix)
        for name,value in dict(alpha_jacobian=immutable(fz),quote_jacobian=immutable(fq),
                residuals=tuple(float(x) for x in actual),condition_number=result.condition_number).items():
            object.__setattr__(self,name,value)
        object.__setattr__(self,"identity",sha256(repr((fit.calibration_digest,fit.quote_digest,
            self.alpha_jacobian,self.quote_jacobian)).encode()).hexdigest())

    def validate_source(self):
        """Revalidate actual calibration instrument/curve receipts before reuse."""
        fit=self.calibration
        if source_curve_digest(self.curve)!=fit.source_curve_digest:
            raise ValueError("LGM calibration discount curve receipt changed")
        for inst in fit.instruments:
            projection=self.projection_curve if self.projection_curves is None else self.projection_curves.get(inst.projection_curve_digest)
            _validate_curve(inst,self.curve,projection)

    def project(self,alpha_gradient):
        """Raw quote derivatives of an objective, from its calibrated alpha cotangent."""
        self.validate_source()
        return project_calibration_quote_adjoint(alpha_gradient,self.alpha_jacobian,self.quote_jacobian,
            model_identity=self.calibration.calibration_digest,quote_identity=self.identity)
