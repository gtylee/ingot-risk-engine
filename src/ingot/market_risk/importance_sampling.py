"""Defensive Gaussian importance sampling under an explicit physical P model.

Change only the distribution of the latent standard normal. The physical
loading, pricing function, loss sign, and reporting currency stay unchanged.
Raw likelihood ratios are p(z)/q(z), not fitted scenario probabilities.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from hashlib import sha256
from math import fsum, isfinite
from statistics import NormalDist

import numpy as np

from ingot.exposure.array_storage import Float64Array
from ingot.market_risk.empirical_tail import finite_vector, validate_confidence
from ingot.market_risk.exact_reference import ExactMarketRiskResult
from ingot.market_risk.importance_tail import (
    ImportanceTailEstimate, estimate_likelihood_ratio_tail, estimate_likelihood_ratio_tails,
    direct_likelihood_ratio_survival,
)
from ingot.market_risk.shocks import (
    MarketShockBatch, ShockAxis, _finite_storage, _identifier, _reject_masked,
)
from ingot.risk_factors import RiskFactorKey


def _digest(payload, *arrays):
    h=sha256(repr(payload).encode("utf-8"))
    for array in arrays:
        h.update(array.astype("<f8",copy=False).tobytes(order="C"))
    return h.hexdigest()


def _matrix(values, columns, label):
    _reject_masked(values,label=label)
    try:
        shape=np.shape(values)
    except ValueError as exc:
        raise ValueError(f"{label} must be a rectangular matrix") from exc
    if len(shape)!=2 or shape[0]<1 or shape[1]!=columns:
        raise ValueError(f"{label} must have nonempty rows and {columns} columns")
    return _finite_storage(values,label=label,shape=shape)


@dataclass(frozen=True, slots=True, eq=False, init=False)
class GaussianPhysicalModel:
    """Cross-factor loading from named independent standard-normal P shocks.

    For an absolute ShockAxis, x = loading @ z is an additive physical
    shift. For a relative axis, exp(x)-1 is the relative shift. This explicit
    log mapping preserves positive spot levels. There is no implicit drift
    correction, calibration to history, or Q-measure conversion.
    """
    latent_names: tuple[str,...]
    axes: tuple[ShockAxis,...]
    base_values: Mapping[RiskFactorKey,float]
    base_id: str
    reporting_currency: str
    provenance: str
    identity: str
    _loading: Float64Array=field(repr=False)

    def __init__(self, *, latent_names: Sequence[str], axes: Sequence[ShockAxis],
                 loading, base_values: Mapping[RiskFactorKey,float], base_id: str,
                 reporting_currency: str, provenance: str):
        if isinstance(latent_names,(str,bytes)):
            raise ValueError("latent names must be ordered unique IDs")
        names=tuple(_identifier(x,"latent name") for x in latent_names)
        if not names or len(set(names))!=len(names):
            raise ValueError("latent names must be nonempty and unique")
        axes=tuple(axes)
        # Reuse the existing physical source/axis/base validator with a
        # single zero-shock row, not a second set of market semantics.
        zero=MarketShockBatch((str(base_id)+":model-check",),axes,
            np.zeros((1,len(axes))),[1.],base_values,base_id,
            reporting_currency,provenance)
        matrix=_finite_storage(loading,label="Gaussian physical loading",
                               shape=(len(axes),len(names)))
        if any(axis.shift_kind=="relative" and zero.base_values[axis.key]<=0.
               for axis in axes):
            raise ValueError("log-relative Gaussian shocks require positive base factors")
        ident=_digest(("GaussianPhysicalModel-v1",names,zero.risk_axis.identity,
            tuple(axis.shift_kind for axis in axes),zero.base_id,
            zero.reporting_currency,zero.provenance,"P"),
            zero.base_array,matrix.array)
        for name,value in (("latent_names",names),("axes",axes),("base_values",zero.base_values),
                ("base_id",zero.base_id),("reporting_currency",zero.reporting_currency),
                ("provenance",zero.provenance),("identity",ident),("_loading",matrix)):
            object.__setattr__(self,name,value)

    @property
    def measure(self):
        return "P"

    @property
    def dimension(self):
        return len(self.latent_names)

    @property
    def loading(self):
        return self._loading.array

    def shock_batch(self, innovations, weights, scenario_ids, *, provenance: str):
        """Translate an ordered latent sample without changing its relative mass."""
        z=_matrix(innovations,self.dimension,"latent Gaussian innovations").array
        try:
            with np.errstate(over="raise",invalid="raise",under="ignore"):
                shifts=z@self.loading.T
                relative=tuple(i for i,axis in enumerate(self.axes) if axis.shift_kind=="relative")
                if relative:
                    shifts[:,relative]=np.expm1(shifts[:,relative])
                    bases=np.asarray([self.base_values[self.axes[i].key] for i in relative])
                    if (np.any(shifts[:,relative]<=-1.)
                            or np.any(bases*(1.+shifts[:,relative])<=0.)):
                        raise ValueError("relative Gaussian shift is too negative to preserve positive factors")
        except FloatingPointError as exc:
            raise ValueError("nonfinite Gaussian physical shock transform") from exc
        return MarketShockBatch(scenario_ids,self.axes,shifts,weights,self.base_values,
            self.base_id,self.reporting_currency,
            f"{self.provenance}; model={self.identity}; {_identifier(provenance,'draw provenance')}")


@dataclass(frozen=True, slots=True, eq=False, init=False)
class GaussianMixtureProposal:
    """Mixture of N(mean_k,I), with an explicitly positive nominal component."""
    target_identity: str
    latent_names: tuple[str,...]
    probabilities: tuple[float,...]
    nominal_mass: float
    provenance: str
    identity: str
    _means: Float64Array=field(repr=False)

    def __init__(self,model: GaussianPhysicalModel, *, probabilities, means, provenance: str):
        if not isinstance(model,GaussianPhysicalModel):
            raise TypeError("proposal requires an explicit Gaussian physical target")
        p=finite_vector(probabilities,"mixture probabilities")
        if np.any(p<=0.) or abs(fsum(map(float,p))-1.)>1e-12:
            raise ValueError("mixture probabilities must be positive and sum to one")
        p/=fsum(map(float,p))
        means=_finite_storage(means,label="mixture means",shape=(len(p),model.dimension))
        nominal=np.all(means.array==0.,axis=1)
        if np.count_nonzero(nominal)!=1:
            raise ValueError("defensive mixture requires exactly one unshifted nominal component")
        nominal_mass=float(p[nominal][0])
        if not isfinite(1./nominal_mass):
            raise ValueError("defensive nominal mass has an unrepresentable weight bound")
        try:
            with np.errstate(over="raise",invalid="raise"):
                squared=np.einsum("ij,ij->i",means.array,means.array)
        except FloatingPointError as exc:
            raise ValueError("mixture mean norm must be finite") from exc
        if not np.isfinite(squared).all():
            raise ValueError("mixture mean norm must be finite")
        label=_identifier(provenance,"proposal provenance")
        ident=_digest(("GaussianMixtureProposal-v1",model.identity,label),p,means.array)
        for name,value in (("target_identity",model.identity),("latent_names",model.latent_names),
            ("probabilities",tuple(map(float,p))),("nominal_mass",nominal_mass),
            ("provenance",label),("identity",ident),("_means",means)):
            object.__setattr__(self,name,value)

    @classmethod
    def nominal(cls,model):
        if not isinstance(model,GaussianPhysicalModel):
            raise TypeError("nominal proposal requires an explicit Gaussian physical target")
        return cls(model,probabilities=(1.,),means=np.zeros((1,model.dimension)),
                   provenance="nominal independent standard Gaussian")

    @property
    def means(self):
        return self._means.array

    def log_likelihood_ratio(self,innovations):
        """Exact latent Gaussian mixture log p/q, evaluated via log-sum-exp."""
        z=_matrix(innovations,len(self.latent_names),"latent Gaussian innovations").array
        means=self.means
        try:
            with np.errstate(over="raise",invalid="raise",under="ignore"):
                terms=z@means.T - .5*np.einsum("ij,ij->i",means,means)
                terms+=np.log(self.probabilities)
                values=-np.logaddexp.reduce(terms,axis=1)
        except FloatingPointError as exc:
            raise ValueError("nonfinite Gaussian log likelihood ratio") from exc
        return _finite_storage(values,label="log likelihood ratio",shape=(len(z),)).array

    def likelihood_ratio(self,innovations):
        """Positive raw ratios; reject numerical underflow instead of clipping."""
        with np.errstate(over="ignore",under="ignore",invalid="ignore"):
            weights=np.exp(self.log_likelihood_ratio(innovations))
        if (not np.isfinite(weights).all() or np.any(weights<=0.)
                or np.any(weights>np.nextafter(1./self.nominal_mass,np.inf)*(1.+1e-14))):
            raise ValueError("likelihood ratio is unrepresentable or exceeds its defensive bound")
        return _finite_storage(weights,label="likelihood ratio",shape=weights.shape).array


def _check_exact_result(batch,result):
    if (not isinstance(result,ExactMarketRiskResult) or result.batch_digest!=batch.digest
            or result.scenario_ids!=batch.scenario_ids or result.base_id!=batch.base_id
            or result.reporting_currency!=batch.reporting_currency
            or not np.array_equal(result.weights,batch.weights)):
        raise ValueError("loss receipts do not belong to this ordered source shock batch")


_PILOT_TOKEN=object()


@dataclass(frozen=True, slots=True)
class GaussianTailPilot:
    """Independent, deterministic central-difference tilt-fit receipt."""
    target_identity: str
    source_batch_digest: str
    valuation_identity: str
    base_fingerprint: str
    step: float
    gradient: tuple[float,...]
    direction: tuple[float,...]
    scenario_pricings: int
    base_pricings: int
    identity: str
    _token: InitVar[object]=None

    def __post_init__(self,_token):
        if _token is not _PILOT_TOKEN:
            raise TypeError("use fit_gaussian_tail_pilot to construct a source-bound direction")

    @property
    def seed(self):
        # This is a deterministic +/- bump design, not an evaluation draw.
        return None

    @property
    def total_pricings(self):
        return self.scenario_pricings+self.base_pricings


def fit_gaussian_tail_pilot(
    model: GaussianPhysicalModel, evaluate: Callable[[MarketShockBatch],ExactMarketRiskResult],
    *, step: float=1e-3, valuation_identity: str,
):
    """Fit direction from independently priced +/- latent steps, not tail draws.

    The full cost is 2*d scenario valuations plus one base. No random pilot
    seed is used; the deterministic design is separate from every MC sample.
    The declared valuation identity should bind the frozen pricing portfolio.
    """
    if (not isinstance(model,GaussianPhysicalModel) or not callable(evaluate)
            or isinstance(step,(bool,np.bool_)) or not isinstance(step,(float,int))
            or not isfinite(step) or step<=0.):
        raise ValueError("pilot requires model, exact valuation callable and positive finite step")
    valuation_identity=_identifier(valuation_identity,"pilot valuation identity")
    d=model.dimension
    unit=np.eye(d,dtype=np.float64)*step
    z=np.concatenate((unit,-unit),axis=0)
    ids=tuple(f"{model.base_id}:pilot:{sign}:{name}" for sign in ("plus","minus")
              for name in model.latent_names)
    batch=model.shock_batch(z,np.ones(2*d),ids,
                            provenance=f"deterministic-central-difference-pilot:{valuation_identity}")
    result=evaluate(batch)
    _check_exact_result(batch,result)
    try:
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            gradient=finite_vector((result.losses[:d]-result.losses[d:])/(2.*step),
                                   "pilot gradient",size=d)
    except FloatingPointError as exc:
        raise ValueError("finite-difference pilot gradient is unrepresentable") from exc
    scale=np.max(np.abs(gradient))
    if scale<=0.:
        raise ValueError("zero pilot gradient cannot define a tail direction; use nominal proposal")
    scaled=gradient/scale
    direction=scaled/np.linalg.norm(scaled)
    identity=_digest(("GaussianTailPilot-v1",model.identity,batch.digest,valuation_identity,
        result.base.fingerprint,tuple(row.valuation.fingerprint for row in result.scenarios),step),
        result.losses,gradient,direction)
    return GaussianTailPilot(model.identity,batch.digest,valuation_identity,result.base.fingerprint,
        float(step),tuple(map(float,gradient)),tuple(map(float,direction)),2*d,1,identity,_PILOT_TOKEN)


def directional_gaussian_mixture(
    model: GaussianPhysicalModel, pilot: GaussianTailPilot, confidence_levels=(.99,.999),
    *, nominal_mass: float=.2,
):
    """Spread the tilted mass equally across independently selected upper-tail levels."""
    if (not isinstance(model,GaussianPhysicalModel) or not isinstance(pilot,GaussianTailPilot)
            or pilot.target_identity!=model.identity
            or pilot.scenario_pricings!=2*model.dimension or pilot.base_pricings!=1):
        raise ValueError("tail pilot does not belong to the Gaussian physical target")
    direction=finite_vector(pilot.direction,"pilot direction",size=model.dimension)
    gradient=finite_vector(pilot.gradient,"pilot gradient",size=model.dimension)
    scale=np.max(np.abs(gradient))
    if (scale<=0. or abs(np.linalg.norm(direction)-1.)>1e-12
            or not np.allclose(gradient/scale/np.linalg.norm(gradient/scale),direction,rtol=0.,atol=1e-12)):
        raise ValueError("pilot direction is not its normalized loss gradient")
    levels=tuple(validate_confidence(level) for level in confidence_levels)
    if not levels or min(levels)<=.5 or len(set(levels))!=len(levels):
        raise ValueError("directional mixture requires unique upper-tail confidence levels above one half")
    if (isinstance(nominal_mass,(bool,np.bool_)) or not isinstance(nominal_mass,(int,float))
            or not isfinite(nominal_mass) or not 0.<nominal_mass<1.):
        raise ValueError("nominal mass must be strictly between zero and one")
    magnitudes=np.array([0.,*(NormalDist().inv_cdf(q) for q in levels)])
    return GaussianMixtureProposal(model,
        probabilities=(nominal_mass,*((1.-nominal_mass)/len(levels),)*len(levels)),
        means=magnitudes[:,None]*direction[None,:],
        provenance=f"central-difference-pilot:{pilot.identity}; levels={levels!r}")


@dataclass(frozen=True, slots=True, eq=False, init=False)
class GaussianImportanceDraw:
    """Factory-created immutable draw and its exact source-bound physical batch."""
    proposal: GaussianMixtureProposal
    batch: MarketShockBatch
    seed: int
    component_ids: tuple[int,...]
    identity: str
    _innovations: Float64Array=field(repr=False)

    def __init__(self,model:GaussianPhysicalModel,proposal:GaussianMixtureProposal, *,
                 count:int,seed:int):
        if (not isinstance(model,GaussianPhysicalModel) or not isinstance(proposal,GaussianMixtureProposal)
                or proposal.target_identity!=model.identity):
            raise ValueError("proposal must bind the exact Gaussian physical target")
        if type(count) is not int or count<=0 or type(seed) is not int or seed<0:
            raise ValueError("draw count and nonnegative integer seed are required")
        rng=np.random.Generator(np.random.PCG64(seed))
        z=rng.standard_normal((count,model.dimension))
        component=rng.choice(len(proposal.probabilities),size=count,p=proposal.probabilities)
        z+=proposal.means[component]
        latent=_finite_storage(z,label="latent draw",shape=z.shape)
        weights=proposal.likelihood_ratio(latent)
        identity=_digest(("GaussianImportanceDraw-v1",proposal.identity,model.identity,
                          count,seed,"numpy-PCG64",np.__version__,tuple(map(int,component))),z,weights)
        ids=tuple(f"{model.base_id}:is:{identity}:{i}" for i in range(count))
        batch=model.shock_batch(latent,weights,ids,
            provenance=f"importance draw={identity}; proposal={proposal.identity}; seed={seed}")
        for name,value in (("proposal",proposal),("batch",batch),("seed",seed),
                ("component_ids",tuple(map(int,component))),("identity",identity),
                ("_innovations",latent)):
            object.__setattr__(self,name,value)

    @property
    def innovations(self):
        return self._innovations.array

    @property
    def likelihood_ratios(self):
        return self.batch.weights


def estimate_draw_tails(draw:GaussianImportanceDraw,result:ExactMarketRiskResult,
                        confidence_levels,*,method="self_normalized"):
    """Reuse one source-bound exact sample for multiple confidence levels."""
    if not isinstance(draw,GaussianImportanceDraw):
        raise TypeError("importance tail requires a source-bound Gaussian draw")
    _check_exact_result(draw.batch,result)
    return estimate_likelihood_ratio_tails(result.losses,draw.likelihood_ratios,
                                           confidence_levels,method=method)


def estimate_draw_tail(draw:GaussianImportanceDraw,result:ExactMarketRiskResult,
                       confidence:float,*,method="self_normalized"):
    """Verify exact scenario order and source receipt before tail estimation."""
    return estimate_draw_tails(draw,result,(confidence,),method=method)[0]


__all__=["GaussianPhysicalModel","GaussianMixtureProposal","GaussianTailPilot",
         "fit_gaussian_tail_pilot","directional_gaussian_mixture","GaussianImportanceDraw",
         "ImportanceTailEstimate","estimate_likelihood_ratio_tail","estimate_likelihood_ratio_tails",
         "estimate_draw_tail","estimate_draw_tails",
         "direct_likelihood_ratio_survival"]
