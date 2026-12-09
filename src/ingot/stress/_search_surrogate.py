"""Small regularized NumPy-only loss approximators used only to propose marks."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class RidgeModel:
    name: str
    coefficients: np.ndarray
    pairs: tuple[tuple[int, int], ...]
    dimension: int
    origin: np.ndarray
    intercept: bool
    scale: float

    def features(self, rows):
        points = np.atleast_2d(rows)-self.origin
        pieces = [points]
        if self.pairs:
            i,j = np.array(self.pairs,dtype=int).T
            pieces.append(points[:,i]*points[:,j])
        if self.intercept:
            pieces.append(np.ones((len(points),1)))
        return np.concatenate(pieces,axis=1)

    def predict(self, rows):
        return self.scale*(self.features(rows) @ self.coefficients)

    def gradient(self, row):
        x = np.asarray(row)-self.origin
        gradient = self.coefficients[:self.dimension].copy()
        for (i,j),coefficient in zip(self.pairs,self.coefficients[self.dimension:],strict=False):
            gradient[i] += coefficient*x[j]
            gradient[j] += coefficient*x[i]
        return gradient


def fit_ridge_models(points, losses, *, base_origin):
    """No extra Greek calls or holdout fitting. Fixed regularization.

    A dense quadratic trial is heavily regularized rather than advertised
    as an identifiable set of Greeks. Dual ridge solves a training-sized
    linear system if the feature basis is wider than the label set.
    """
    points = np.asarray(points,dtype=float)
    losses = np.asarray(losses,dtype=float)
    d = points.shape[1]
    scale = max(1.,float(np.max(np.abs(losses))))
    origin = np.zeros(d) if base_origin is None else np.asarray(base_origin,dtype=float)
    intercept = base_origin is None
    models = []
    candidates = (
        ("ridge_linear",(),.04),
        ("ridge_diagonal",tuple((i,i) for i in range(d)),.20),
        ("ridge_quadratic",tuple((i,j) for i in range(d) for j in range(i,d)),.45),
    )
    # Above 31 effective factors, avoid a large underdetermined dense
    # pair basis. Explicit larger label designs use linear/diagonal only.
    for name,pairs,reg in (candidates if d<=31 else candidates[:2]):
        count=d+len(pairs)+int(intercept)
        model=RidgeModel(name,np.zeros(count),pairs,d,origin,intercept,scale)
        matrix=model.features(points)
        ridge=np.full(count,reg)
        ridge[:d]=.04
        if intercept:
            ridge[-1]=.001
        weighted=matrix/np.sqrt(ridge)
        target=losses/scale
        if count>len(points):
            dual=np.linalg.solve(weighted @ weighted.T+np.eye(len(points)),target)
            coeff=weighted.T @ dual
        else:
            coeff=np.linalg.solve(weighted.T @ weighted+np.eye(count),weighted.T @ target)
        model.coefficients=coeff/np.sqrt(ridge)
        if not np.isfinite(model.coefficients).all():
            raise ValueError("nonfinite stress proxy fit")
        models.append(model)
    return tuple(models)


def model_metrics(model,points,actual):
    error=model.predict(points)-actual
    if not np.isfinite(error).all():
        raise ValueError("nonfinite held-out proxy errors")
    scale=max(1.,float(np.max(np.abs(error))))
    return float(np.max(np.abs(error))),float(scale*np.sqrt(np.mean((error/scale)**2)))


def _unique(points):
    seen=set()
    for point in points:
        if point is not None and point not in seen:
            seen.add(point);yield point


def model_candidates(model, geometry, pool, *, count, starts=4, steps=12):
    """Continuous feasible optimization plus bounded latent proposal ranking.

    For a centred unconstrained ellipsoid the gradient support ray is exact.
    Under intersecting constraints only feasible proposals are claimed.
    """
    rows=geometry.latent(pool)
    estimates=model.predict(rows)
    if not np.isfinite(estimates).all():
        raise ValueError("nonfinite stress proxy proposal predictions")
    ordered=np.argsort(-estimates,kind="stable")
    anchor=tuple(float(v) for v in geometry.anchor)
    gradient=model.gradient(geometry.latent([anchor])[0])
    candidates=[pool[i] for i in ordered[:max(starts,count)]]
    candidates.extend(_unique((geometry.ray(gradient),geometry.ray(np.sign(gradient)),anchor)))
    # A feasible conditional-gradient iteration. All accepted points pass
    # domain.contains; no assertion that proxy support is globally solved.
    initial=sorted(_unique(candidates),
        key=lambda point:-float(model.predict(geometry.latent([point]))[0]))[:starts]
    local=[]
    for begin in initial:
        current=begin
        for _ in range(steps):
            z=geometry.latent([current])[0]
            gradient=model.gradient(z)
            support=pool[int(np.argmax(rows @ gradient))]
            possible=tuple(_unique((support,geometry.ray(gradient),geometry.ray(np.sign(gradient)))))
            targets=[current]
            for point in possible:
                for fraction in (.25,.5,1.):
                    mixed=geometry.interpolate(current,point,fraction)
                    if mixed is not None:
                        targets.append(mixed)
            values=model.predict(geometry.latent(targets))
            best=targets[int(np.argmax(values))]
            if best==current:
                break
            current=best
        local.append(current)
    all_points=tuple(_unique((*local,*candidates,*(pool[i] for i in ordered[:max(64,8*count)]))))
    ranked=np.argsort(-model.predict(geometry.latent(all_points)),kind="stable")
    # Spatial diversity in dimensionless latent coordinates.
    selected=[];selected_latent=[]
    latent=geometry.latent(all_points)
    for i in ranked:
        if all(np.linalg.norm(latent[i]-previous)>=.025 for previous in selected_latent):
            selected.append(all_points[i]); selected_latent.append(latent[i])
            if len(selected)>=count:
                break
    return selected
