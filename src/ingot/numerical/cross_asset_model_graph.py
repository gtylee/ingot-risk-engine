"""Differentiable native ordered LGM/FX transitions, on fixed Brownian coordinates.

The actual source model's knot schedules, FX orientations and clocks stay
immutable; the leaf vector contains only physical alpha, kappa, sigma and
lower-triangle correlation parameters. Correlation derivatives are local
interior directions, not derivatives along a singular PSD manifold.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite, log

import numpy as np

from ingot.numerical.backend import NumericalBackend
from ingot.simulation.cross_asset_lgm import CrossAssetLgmSpec
from ingot.simulation.cross_asset_time_segments import cross_asset_time_segments
from ingot.simulation.cross_asset_paths import _ore_exact_covariance_factor


@dataclass(frozen=True, slots=True)
class CrossAssetParameterKey:
    kind: str
    qualifier: str
    bucket: int


@dataclass(frozen=True, slots=True)
class CrossAssetModelGraph:
    """Resolved parameter positions and differentiable transition evaluation."""
    spec: CrossAssetLgmSpec
    keys: tuple[CrossAssetParameterKey, ...] = field(init=False)
    values: tuple[float, ...] = field(init=False)
    rate_alpha: tuple[slice, ...] = field(init=False, repr=False)
    rate_kappa: tuple[slice, ...] = field(init=False, repr=False)
    fx_sigma: tuple[slice, ...] = field(init=False, repr=False)
    correlation_slice: slice = field(init=False, repr=False)
    correlation_pairs: tuple[tuple[int, int], ...] = field(init=False)
    identity: str = field(init=False)

    def __post_init__(self):
        if not isinstance(self.spec, CrossAssetLgmSpec):
            raise TypeError("resolved ordered cross-asset LGM model required")
        spec = self.spec
        corr = np.asarray(spec.correlation, dtype=np.float64)
        # A rank-changing constrained correlation bump has no unique interior
        # pathwise derivative. Don't rotate into an eigenbasis or salvage.
        if np.linalg.eigvalsh(corr)[0] <= 1e-10:
            raise ValueError("AAD requires strictly positive definite correlation")
        keys, values = [], []
        def append(kind, name, sequence):
            start = len(values)
            keys.extend(CrossAssetParameterKey(kind, name, i) for i in range(len(sequence)))
            values.extend(float(value) for value in sequence)
            return slice(start, len(values))
        alpha, kappa, sigma = [], [], []
        for ccy, params in spec.rate_params:
            if min(params.alpha_values) <= 0:
                raise ValueError("AAD requires positive interior alpha parameters")
            alpha.append(append("LGM_ALPHA", ccy, params.alpha_values))
            kappa.append(append("LGM_KAPPA", ccy, params.kappa_values))
        for factor in spec.fx_factors:
            if min(factor.sigma_values) <= 0:
                raise ValueError("AAD requires positive interior FX sigma parameters")
            sigma.append(append("FX_SIGMA", factor.pair, factor.sigma_values))
        rows, cols = np.tril_indices(len(spec.factor_order), -1)
        pairs = tuple((int(row), int(col)) for row, col in zip(rows, cols, strict=True))
        correlation_start = len(values)
        for index, (row, col) in enumerate(pairs):
            keys.append(CrossAssetParameterKey("CORRELATION", f"{spec.factor_order[row]}|{spec.factor_order[col]}", index))
            values.append(corr[row, col])
        result = dict(keys=tuple(keys), values=tuple(values), rate_alpha=tuple(alpha),
                      rate_kappa=tuple(kappa), fx_sigma=tuple(sigma), correlation_pairs=pairs,
                      correlation_slice=slice(correlation_start, len(values)))
        for name, value in result.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "identity", sha256(repr((self.keys, self.values,
            spec.factor_order, spec.measure, spec.process_clock, tuple((p.alpha_times, p.kappa_times,
                p.scaling, p.shift,p.model_reference_date,p.model_day_counter,p.provenance) for _, p in spec.rate_params),
            tuple(f.sigma_times for f in spec.fx_factors))).encode()).hexdigest())

    def correlation(self, parameters):
        import torch
        size = len(self.spec.factor_order)
        result = torch.eye(size, dtype=parameters.dtype, device=parameters.device)
        if self.correlation_pairs:
            row, col = zip(*self.correlation_pairs, strict=True)
            indices = (torch.tensor(row, device=parameters.device), torch.tensor(col, device=parameters.device))
            lower = torch.zeros_like(result).index_put(indices, parameters[self.correlation_slice])
            result = result + lower + lower.T
        return result

    def loading(self, factor: int, times, parameters):
        """Exact native LGM H on arbitrary static model-time coordinates."""
        import torch
        params = self.spec.rate_params[factor][1]
        kappa = parameters[self.rate_kappa[factor]]
        times = np.asarray(times, dtype=np.float64)
        edges = (0.0, *params.kappa_times)
        widths = np.stack([np.clip(times-left, 0.0, edges[i+1]-left if i+1<len(edges) else np.inf)
                           for i,left in enumerate(edges)])
        widths = torch.tensor(widths, dtype=parameters.dtype, device=parameters.device)
        result = torch.zeros_like(widths[0])
        decay = torch.ones_like(result)
        for i,width in enumerate(widths):
            k = kappa[i]
            near_zero = torch.abs(k*width)<1e-7
            denom = torch.where(torch.abs(k)<1e-15, torch.ones_like(k), k)
            direct = -torch.expm1(-k*width)/denom
            series = width*(1-k*width/2+(k*width)**2/6)
            result = result+decay*torch.where(near_zero,series,direct)
            decay = decay*torch.exp(-k*width)
        return params.shift+params.scaling*result

    def zeta(self, factor: int, time: float, parameters):
        import torch
        params = self.spec.rate_params[factor][1]
        edges = (0.0, *params.alpha_times)
        widths = tuple(max(0.,min(time,edges[i+1] if i+1<len(edges) else time)-left)
                       for i,left in enumerate(edges))
        alpha = parameters[self.rate_alpha[factor]] / params.scaling
        return torch.dot(alpha.square(), torch.tensor(widths,dtype=parameters.dtype,device=parameters.device))

    def transition(self, start: float, end: float, parameters, *, require_fx_curves=True):
        """Graph-bearing mean/covariance on the source's full Brownian order."""
        import torch
        if not isfinite(start) or not isfinite(end) or not 0<=start<end:
            raise ValueError("cross-asset transition times must increase")
        spec = self.spec
        if (parameters.shape != (len(self.keys),) or parameters.dtype != torch.float64
                or parameters.device.type != "cpu" or not bool(torch.isfinite(parameters).all())):
            raise ValueError("physical model vector must be finite CPU float64 and match its ordered axis")
        if any(not bool((parameters[section]>0).all()) for section in (*self.rate_alpha,*self.fx_sigma)):
            raise ValueError("AAD requires strictly positive interior volatilities")
        if spec.fx_factors and not spec.rate_curves and require_fx_curves:
            raise ValueError("FX transition means require explicit dated curves")
        if any(end>curve.horizon for _,curve in spec.rate_curves):
            raise ValueError("cross-asset transition exceeds a configured curve horizon")
        n_rates, n_fx = len(spec.currencies), len(spec.fx_factors)
        dim = len(spec.factor_order)
        corr = self.correlation(parameters)
        if np.linalg.eigvalsh(corr.detach().numpy())[0] <= 1e-10:
            raise ValueError("AAD requires strictly positive definite correlation")
        H_start = self.loading_batch(start, parameters)
        H_end = self.loading_batch(end, parameters)
        zeta_start = torch.stack([self.zeta(i,start,parameters) for i in range(n_rates)])
        zeta_end = torch.stack([self.zeta(i,end,parameters) for i in range(n_rates)])
        zero = parameters.sum()*0.0
        covariance = zero.expand(dim,dim)
        alpha_products = zero.expand(n_rates,n_rates)
        int_h2 = zero.expand(n_rates)
        int_h_self = zero.expand(n_rates)
        int_h_pair = zero.expand(n_rates,n_rates)
        int_h_rate_pair = zero.expand(n_rates,n_rates)
        int_rate_sigma = zero.expand(n_rates,n_fx)
        int_h_rate_sigma = zero.expand(n_rates,n_fx)
        int_sigma2 = zero.expand(n_fx)
        nodes, weights = np.polynomial.legendre.leggauss(64)
        edges = cross_asset_time_segments(spec,start,end)
        for left,right in zip(edges,edges[1:]):
            midpoint,half = .5*(left+right),.5*(right-left)
            points,ws = midpoint+half*nodes,half*weights
            w = torch.tensor(ws,dtype=parameters.dtype,device=parameters.device)
            alpha = torch.stack([parameters[self.rate_alpha[i]][int(np.searchsorted(p.alpha_times,midpoint,side="right"))]/p.scaling
                                 for i,(_,p) in enumerate(spec.rate_params)])
            h = torch.stack([self.loading(i,points,parameters) for i in range(n_rates)])
            sigma = (torch.stack([parameters[self.fx_sigma[j]][int(np.searchsorted(f.sigma_times,midpoint,side="right"))]
                                 for j,f in enumerate(spec.fx_factors)]) if n_fx else zero.expand(0))
            rows = []
            for i in range(n_rates):
                rows.append(torch.stack([alpha[i].expand(len(points)) if col==i else zero.expand(len(points))
                                         for col in range(dim)],dim=1))
            for j,factor in enumerate(spec.fx_factors):
                foreign = spec.currencies.index(factor.base_currency)
                rows.append(torch.stack([(H_end[0]-h[0])*alpha[0] if col==0 else
                    -(H_end[foreign]-h[foreign])*alpha[foreign] if col==foreign else
                    sigma[j].expand(len(points)) if col==n_rates+j else zero.expand(len(points))
                    for col in range(dim)],dim=1))
            diffusion = torch.stack(rows,dim=1)
            covariance = covariance+torch.einsum("n,nij,jk,nlk->il",w,diffusion,corr,diffusion)
            weighted_h = torch.einsum("n,in->i",w,h)
            width=right-left
            alpha_outer=alpha[:,None]*alpha[None,:]
            alpha_products=alpha_products+alpha_outer*width
            int_h2=int_h2+torch.einsum("n,in->i",w,h.square())*alpha.square()
            int_h_self=int_h_self+weighted_h*alpha.square()
            int_h_pair=int_h_pair+torch.einsum("n,in,jn->ij",w,h,h)*alpha_outer
            int_h_rate_pair=int_h_rate_pair+weighted_h[:,None]*alpha_outer
            int_rate_sigma=int_rate_sigma+alpha[:,None]*sigma[None,:]*width
            int_h_rate_sigma=int_h_rate_sigma+weighted_h[:,None]*alpha[:,None]*sigma[None,:]
            int_sigma2=int_sigma2+sigma.square()*width
        # The independent native transition replaces the IR prefix with exact
        # variance clock and covariance integrals, not quadrature approximations.
        ir = corr[:n_rates,:n_rates]*alpha_products
        ir = ir-torch.diag(torch.diag(ir))+torch.diag(zeta_end-zeta_start)
        covariance = torch.cat((torch.cat((ir,covariance[:n_rates,n_rates:]),dim=1),
                                covariance[n_rates:]),dim=0)
        covariance=(covariance+covariance.T)*.5
        means=[zero]
        for i in range(1,n_rates):
            means.append(-int_h_self[i]+corr[0,i]*int_h_rate_pair[0,i]
                         -corr[i,n_rates+i-1]*int_rate_sigma[i,i-1])
        for j,factor in enumerate(spec.fx_factors):
            foreign=spec.currencies.index(factor.base_currency)
            if not spec.rate_curves:
                means.append(zero)
                continue
            curves=tuple(curve for _,curve in spec.rate_curves)
            d0,d1,f0,f1=(curves[0].discount(start),curves[0].discount(end),
                          curves[foreign].discount(start),curves[foreign].discount(end))
            carry=log(f1/f0*d0/d1)
            domestic_end,foreign_end=H_end[0],H_end[foreign]
            domestic_start,foreign_start=H_start[0],H_start[foreign]
            rho_df,rho_dx,rho_fx=corr[0,foreign],corr[0,n_rates+j],corr[foreign,n_rates+j]
            mean=carry-.5*int_sigma2[j]
            mean=mean+.5*(domestic_end.square()*zeta_end[0]-domestic_start.square()*zeta_start[0]-int_h2[0])
            mean=mean-.5*(foreign_end.square()*zeta_end[foreign]-foreign_start.square()*zeta_start[foreign]-int_h2[foreign])
            mean=mean-foreign_end*(-int_h_self[foreign]+rho_df*int_h_rate_pair[0,foreign]-rho_fx*int_rate_sigma[foreign,j])
            mean=mean-int_h2[foreign]+rho_df*int_h_pair[0,foreign]-rho_fx*int_h_rate_sigma[foreign,j]+rho_dx*int_h_rate_sigma[0,j]
            means.append(mean)
        return torch.stack(means), covariance

    def loading_batch(self, time, parameters):
        import torch
        return torch.stack([self.loading(i,time,parameters) for i in range(len(self.spec.currencies))])

    def factor(self, covariance):
        """Differentiate only the verified native interior ordered factor."""
        import torch
        actual=covariance.detach().cpu().numpy()
        eigen=np.linalg.eigvalsh(actual)
        if not np.isfinite(actual).all() or eigen[0] <= 1e-12*eigen[-1] or eigen[-1]<=0:
            raise ValueError("AAD rejects singular or ill-conditioned transition covariance")
        ordered=_ore_exact_covariance_factor(actual)
        factor=torch.linalg.cholesky(covariance)
        if not np.allclose(factor.detach().cpu().numpy(),ordered,rtol=1e-10,atol=1e-14):
            raise ArithmeticError("differentiable ordered factor differs from native factor")
        return factor

    def torch_vector(self, *, requires_grad=True):
        """A new CPU float64 leaf for one evaluation; no hidden finite differences."""
        return NumericalBackend.torch().array(self.values,requires_grad=requires_grad)
