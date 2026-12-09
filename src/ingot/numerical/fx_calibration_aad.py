"""Implicit FX sigma calibration risk from genuine Black-price residuals.

The raw quote is the source implied Black volatility. The calibrated variable
is the LGM instantaneous sigma bucket. Domestic/foreign curves, rate-factor
parameters, correlations and helper geometry are fixed for this quote-only
projection. The actual ordered cross-asset variance is differentiated, never
identified directly with the quoted volatility.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from math import isfinite, sqrt

import numpy as np

from ingot.numerical.cross_asset_model_graph import CrossAssetModelGraph
from ingot.numerical.backend import NumericalBackend
from ingot.products.black_option import black_graph_value, black_scalar_value
from ingot.numerical.model_risk_aad import project_calibration_quote_adjoint
from ingot.simulation.cross_asset_lgm import cross_asset_fx_variance
from ingot.scenario_identity import canonical_day_counter


@dataclass(frozen=True, slots=True)
class ResolvedFxCalibrationQuote:
    """Caller-resolved source helper, not an ORE XML adapter."""
    quote_id: str
    pair: str
    model_expiry: float
    quote_expiry: float
    volatility: float
    strike: float
    call: bool
    helper_forward: float
    helper_discount: float
    model_forward: float
    model_discount: float
    provenance: str = "explicit-quote"
    expiry_date: date|None = None
    model_time_clock: str|None = None

    def __post_init__(self):
        if (not isinstance(self.quote_id,str) or not self.quote_id.strip()
                or not isinstance(self.pair,str) or not self.pair.strip()
                or type(self.call) is not bool or not isinstance(self.provenance,str) or not self.provenance.strip()
                or any(not isfinite(value) or value<=0 for value in
                (self.model_expiry,self.quote_expiry,self.volatility,self.strike,
                 self.helper_forward,self.helper_discount,self.model_forward,self.model_discount))):
            raise ValueError("resolved FX quote must specify positive pricing coordinates and option orientation")
        if (self.expiry_date is None)!=(self.model_time_clock is None) or (
                self.expiry_date is not None and type(self.expiry_date) is not date):
            raise ValueError("dated FX helper requires an explicit model-time clock")
        if self.model_time_clock is not None:
            object.__setattr__(self,"model_time_clock",canonical_day_counter(self.model_time_clock))
        object.__setattr__(self,"pair",self.pair.upper())


def _black_torch(call, strike, forward, variance, discount):
    import torch
    if float(variance.detach())<=1e-24:
        raise ValueError("FX calibration AAD requires strictly positive interior variance")
    ops=NumericalBackend.torch()
    return discount*black_graph_value(ops.array(forward),ops.array(strike),torch.sqrt(variance),call,ops=ops)


def _black_native(call, strike, forward, variance, discount):
    return discount*black_scalar_value(forward,strike,sqrt(variance),call)


@dataclass(frozen=True, slots=True)
class FxSigmaCalibrationAdjoint:
    """Actual smooth residual Jacobians of one source FX volatility basket."""
    model: CrossAssetModelGraph
    quotes: tuple[ResolvedFxCalibrationQuote,...]
    model_positions: tuple[int,...] = field(init=False)
    parameter_jacobian: tuple[tuple[float,...],...] = field(init=False)
    quote_jacobian: tuple[tuple[float,...],...] = field(init=False)
    residuals: tuple[float,...] = field(init=False)
    condition_number: float = field(init=False)
    identity: str = field(init=False)

    def __post_init__(self):
        import torch
        quotes=tuple(self.quotes)
        if (not isinstance(self.model,CrossAssetModelGraph) or not quotes
                or any(not isinstance(quote,ResolvedFxCalibrationQuote) for quote in quotes)
                or len({quote.quote_id for quote in quotes})!=len(quotes)
                or len({quote.pair for quote in quotes})!=1
                or any(b.model_expiry<=a.model_expiry for a,b in zip(quotes,quotes[1:]))):
            raise ValueError("one ordered, uniquely identified resolved FX basket required")
        matches=[i for i,factor in enumerate(self.model.spec.fx_factors) if factor.pair==quotes[0].pair]
        if len(matches)!=1:
            raise ValueError("FX basket pair differs from configured model orientation")
        index=matches[0]
        factor=self.model.spec.fx_factors[index]
        if (len(quotes)!=len(factor.sigma_values)
                or tuple(quote.model_expiry for quote in quotes[:-1])!=factor.sigma_times):
            raise ValueError("one quote for each actual piecewise sigma interval required")
        positions=tuple(range(self.model.fx_sigma[index].start,self.model.fx_sigma[index].stop))
        leaf=self.model.torch_vector()
        vols=torch.tensor(tuple(q.volatility for q in quotes),dtype=torch.float64,requires_grad=True)
        row=len(self.model.spec.currencies)+index
        residuals,expected=[],[]
        for i,quote in enumerate(quotes):
            _,cov=self.model.transition(0.,quote.model_expiry,leaf,require_fx_curves=False)
            variance=cov[row,row]
            model_price=_black_torch(quote.call,quote.strike,quote.model_forward,variance,quote.model_discount)
            target=_black_torch(quote.call,quote.strike,quote.helper_forward,
                                vols[i].square()*quote.quote_expiry,quote.helper_discount)
            residuals.append(model_price-target)
            native_variance=cross_asset_fx_variance(self.model.spec,quote.model_expiry,index)
            if native_variance<=1e-24:
                raise ValueError("FX calibration AAD requires positive native variance")
            native_price=_black_native(quote.call,quote.strike,quote.model_forward,native_variance,quote.model_discount)
            native_target=_black_native(quote.call,quote.strike,quote.helper_forward,
                               quote.volatility**2*quote.quote_expiry,quote.helper_discount)
            expected.append(native_price-native_target)
        residual=torch.stack(residuals)
        actual=residual.detach().numpy()
        if not np.allclose(actual,expected,rtol=0,atol=1e-11) or np.max(np.abs(actual))>1e-8:
            raise ValueError("resolved FX residuals do not reproduce the native calibrated market")
        fz,fq=[],[]
        for i in range(len(quotes)):
            gp,gq=torch.autograd.grad(residual[i],(leaf,vols),retain_graph=i+1<len(quotes))
            fz.append(gp.detach().numpy()[list(positions)])
            fq.append(gq.detach().numpy())
        fz,fq=np.asarray(fz),np.asarray(fq)
        if np.any(np.diag(fz)<=1e-12) or np.any(np.diag(fq)>=-1e-12):
            raise ValueError("FX calibration is non-monotone or has vanishing vega")
        if np.max(np.abs(np.triu(fz,1)))>1e-13 or np.any(fq-np.diag(np.diag(fq))):
            raise ArithmeticError("calibration derivatives escaped quote/sigma bucket ownership")
        condition=float(np.linalg.cond(fz))
        # Validate before this object can be used, including factorization.
        project_calibration_quote_adjoint(np.zeros(len(positions)),fz,fq)
        def immutable(matrix): return tuple(tuple(float(x) for x in row) for row in matrix)
        for name,value in dict(quotes=quotes,model_positions=positions,parameter_jacobian=immutable(fz),
                quote_jacobian=immutable(fq),residuals=tuple(float(x) for x in actual),
                condition_number=condition).items():
            object.__setattr__(self,name,value)
        object.__setattr__(self,"identity",sha256(repr((self.model.identity,quotes,self.model_positions,
                self.parameter_jacobian,self.quote_jacobian)).encode()).hexdigest())

    def project(self, physical_model_gradient):
        """Project a full model gradient to actual raw source quote vegas."""
        gradient=np.asarray(physical_model_gradient,dtype=np.float64)
        if gradient.shape!=(len(self.model.keys),):
            raise ValueError("model gradient must align with the resolved physical axis")
        return project_calibration_quote_adjoint(gradient[list(self.model_positions)],
            self.parameter_jacobian,self.quote_jacobian,model_identity=self.model.identity,quote_identity=self.identity)
