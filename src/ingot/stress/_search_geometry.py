"""Bounded proposals inside the compiled physical stress domain.

The domain is authoritative. Geometry only generates proposals and never
changes user limits, historical covariance, physical levels, or pricing.
"""
from __future__ import annotations

from math import isfinite, sqrt

import numpy as np

from .domain import StressDomain


def _null_basis(rows, size):
    if not rows:
        return np.eye(size)
    matrix = np.asarray(rows, dtype=float)
    norm = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(norm).all():
        raise ValueError("search equality geometry is nonfinite")
    matrix = matrix[norm > 0.] / norm[norm > 0., None]
    if not len(matrix):
        return np.eye(size)
    _, singular, right = np.linalg.svd(matrix, full_matrices=True)
    tolerance = 64*np.finfo(float).eps*max(matrix.shape)*singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    return right[rank:].T


def _row_limit(value, rate, low, high):
    if rate > 0. and high is not None:
        return (high-value)/rate
    if rate < 0. and low is not None:
        return (low-value)/rate
    return float("inf")


class ProposalGeometry:
    """Dimensionless coordinates on a box/covariance range from a feasible anchor.

    Equality constraints reduce affine directions. Strict physical feasibility
    is checked again on every generated point; a very narrow domain may not
    provide enough distinct representable points. No clipping a caller's
    supplied scenario and no claimed uniform sampling distribution.
    """
    def __init__(self, domain: StressDomain):
        self.domain = domain
        self.anchor = np.array(domain.feasible_anchor, dtype=float)
        self.lower = np.array(domain.lower, dtype=float)
        self.upper = np.array(domain.upper, dtype=float)
        size = len(self.anchor)
        scale = np.maximum(np.abs(self.lower), np.abs(self.upper))
        self.scale = np.where(scale > 0., scale, 1.)
        rows = [np.eye(size)[j] for j in np.flatnonzero(self.lower == self.upper)]
        self.joint = []
        for constraint in domain.joint_constraints:
            weights = np.asarray(constraint.weights, dtype=float)
            lo, hi = constraint.source.lower, constraint.source.upper
            value = constraint.value(domain.feasible_anchor)
            self.joint.append((weights, value, lo, hi))
            if lo is not None and hi is not None and lo == hi:
                rows.append(weights*self.scale)
        dependence = domain.dependence
        self.whitening = None
        self.radius = None
        if dependence is not None:
            self.radius = dependence.radius
            self.whitening = dependence.whitening
            rows.extend(dependence.nullspace*self.scale[None, :])
        basis = _null_basis(rows, size)
        if self.radius == 0.:
            basis = np.empty((size, 0))
        if self.whitening is not None and basis.shape[1]:
            # In the non-null covariance range, equal latent norm means
            # equal Mahalanobis direction norm, independent of bp vs % units.
            matrix = self.whitening @ (self.scale[:, None]*basis)
            _, singular, right = np.linalg.svd(matrix, full_matrices=False)
            tolerance = 64*np.finfo(float).eps*max(matrix.shape)*singular[0] if len(singular) else 0.
            active = singular > tolerance
            basis = basis @ (right[active].T / singular[active][None, :]) * self.radius
        self.basis = self.scale[:, None]*basis
        fixed = self.lower == self.upper
        if dependence is not None:
            fixed |= np.diag(dependence.covariance.array) == 0.
        self.basis[fixed] = 0.
        basis = self.basis/self.scale[:, None]
        self.inverse = np.linalg.pinv(basis) if basis.shape[1] else np.empty((0, size))
        if not np.isfinite(self.basis).all() or not np.isfinite(self.inverse).all():
            raise ValueError("proposal coordinate geometry is nonfinite")
        # A declared anchor can be on a highly one-sided corner. Prefer an
        # independently checked interior centre, leaving the authored domain
        # untouched. Its actual value is preserved in the search receipt.
        if self.dimension:
            midpoint = self.lower/2.+self.upper/2.
            if domain.contains(midpoint):
                self._set_anchor(midpoint)
            else:
                inward = self.inverse @ ((midpoint-self.anchor)/self.scale)
                candidate = self.ray(inward, .5)
                if candidate is not None:
                    self._set_anchor(candidate)

    def _set_anchor(self, point):
        self.anchor = np.asarray(point, dtype=float)
        self.joint = [(weights, constraint.value(tuple(self.anchor)), lo, hi)
            for constraint, (weights, _, lo, hi) in zip(self.domain.joint_constraints,self.joint,strict=True)]

    @property
    def dimension(self):
        return self.basis.shape[1]

    def latent(self, points):
        points = np.atleast_2d(np.asarray(points, dtype=float))
        return ((points-self.anchor)/self.scale) @ self.inverse.T

    def ray(self, direction, fraction=1.):
        """Take a feasible portion of a ray; no historical support invented."""
        direction = np.asarray(direction, dtype=float)
        if direction.shape != (self.dimension,) or not np.isfinite(direction).all():
            raise ValueError("invalid search proposal direction")
        length = float(np.linalg.norm(direction))
        if length <= 0. or not isfinite(length) or not 0. < fraction <= 1.:
            return None
        physical = self.basis @ (direction/length)
        # A finite box always bounds a nonzero physical direction. Compute
        # in the authored movement space, without changing explicit units.
        positive = physical > 0.
        negative = physical < 0.
        cap = float("inf")
        if positive.any():
            cap = min(cap, float(np.min((self.upper[positive]-self.anchor[positive])/physical[positive])))
        if negative.any():
            cap = min(cap, float(np.min((self.lower[negative]-self.anchor[negative])/physical[negative])))
        for weights, value, lower, upper in self.joint:
            rate = float(weights @ physical)
            if lower is not None and upper == lower:
                # Equality directions are already removed; tiny residuals
                # are handled only by the authoritative strict feasibility
                # check, never converted into an arbitrary new tolerance.
                continue
            cap = min(cap, _row_limit(value, rate, lower, upper))
        if self.whitening is not None:
            origin = self.whitening @ self.anchor
            change = self.whitening @ physical
            a = float(change @ change)
            b = float(origin @ change)
            c = min(0., float(origin @ origin) - self.radius**2)
            if a > 0.:
                disc = sqrt(max(0., b*b-a*c))
                boundary = -c/(disc+b) if b > 0. else (disc-b)/a
                cap = min(cap, boundary)
        if not isfinite(cap) or cap <= 0.:
            return None
        step = cap*fraction
        # Inward movement only for internally generated rays. The domain
        # decides all feasibility including strict last-bit boundaries.
        for _ in range(8):
            point = self.anchor+step*physical
            if np.isfinite(point).all() and self.domain.contains(point):
                return tuple(float(v) for v in point)
            step *= 1.-1e-11
        return None

    def interpolate(self, first, last, fraction):
        point = np.asarray(first)+fraction*(np.asarray(last)-np.asarray(first))
        return tuple(float(v) for v in point) if self.domain.contains(point) else None


def balanced_directions(dimension, rng):
    """A full-rank regular simplex, with random reproducible orthogonal basis."""
    if dimension < 1:
        return np.empty((0, 0))
    helmert = np.zeros((dimension, dimension+1))
    for i in range(dimension):
        n = i+1
        helmert[i, :n] = 1./sqrt(n*(n+1))
        helmert[i, n] = -n/sqrt(n*(n+1))
    rotation, _ = np.linalg.qr(rng.standard_normal((dimension, dimension)))
    return sqrt((dimension+1)/dimension)*helmert.T @ rotation


def proposal_stream(geometry, rng, *, balanced=False, axes=True, attempts):
    """Finite, deterministic proposal stream; replay receipts retain actual points."""
    d = geometry.dimension
    if not d:
        return
    if balanced:
        simplex = balanced_directions(d, rng)
        for row in simplex:
            candidate = geometry.ray(row)
            if candidate is not None:
                yield candidate
        # For the default 32-label design, fill between the simplex and
        # antipodes with independent directions, as in the validated POC.
        for _ in range(max(0,32-(d+1))):
            candidate=geometry.ray(rng.standard_normal(d),float(rng.random()**(1./d)))
            if candidate is not None:
                yield candidate
        for row in -simplex:
            candidate=geometry.ray(row)
            if candidate is not None:
                yield candidate
    elif axes:
        for row in np.eye(d):
            for sign in (1., -1.):
                candidate = geometry.ray(sign*row)
                if candidate is not None:
                    yield candidate
    for index in range(attempts):
        direction = rng.standard_normal(d)
        # Alternate boundary and interior moves. These are proposal points,
        # not a claimed independent sample of historical market probabilities.
        fraction = 1. if index%2 else float(rng.random()**(1./d))
        candidate = geometry.ray(direction, fraction)
        if candidate is not None:
            yield candidate
